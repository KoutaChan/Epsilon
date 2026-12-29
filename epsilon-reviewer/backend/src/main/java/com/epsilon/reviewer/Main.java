package com.epsilon.reviewer;

import com.epsilon.agent.app.App;
import com.epsilon.agent.app.Application;
import com.epsilon.agent.app.Command;
import com.epsilon.agent.app.Context;
import com.epsilon.agent.app.Exit;
import com.epsilon.agent.app.Named;
import com.epsilon.agent.app.Outcome;
import com.epsilon.agent.app.Signals;
import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.settings.InvalidSetting;
import com.epsilon.agent.settings.Key;
import com.epsilon.agent.settings.Presence;
import com.epsilon.agent.settings.Range;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.reviewer.api.Reviewer;
import com.epsilon.reviewer.api.ReviewerSettings;
import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.http.HttpReviewer;
import com.epsilon.reviewer.http.ServerConfig;
import com.epsilon.reviewer.stdio.Frame;
import com.epsilon.reviewer.stdio.StdioHost;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Reviewer の入口。HTTP サーバとして動くコマンドと、デスクトップアプリの子プロセスとして動くコマンドを持つ。 */
public final class Main {
  private static final Logger LOG = LoggerFactory.getLogger(Main.class);

  /** 停止の要求が来たかを確かめる間隔（ミリ秒）。 */
  private static final long STOP_CHECK_MILLIS = 200;

  /** 全てのアドレスで待ち受けるときのホストの書き方。ブラウザーが開く URL はここからは分からない。 */
  private static final Set<String> WILDCARD_HOSTS = Set.of("0.0.0.0", "::", "[::]");

  private Main() {}

  /** Reviewer のコマンド。使い方の表示はこの順に並ぶ。 */
  public sealed interface ReviewerCommand extends Command<ReviewerSettings> permits Serve, Engine {}

  /**
   * HTTP サーバとして動く。SIGTERM か SIGINT を受けると、処理中の要求が終わるのを待ってから止まる。
   *
   * @param origin 画面を公開する origin。null なら http://host:port
   * @param models models.json。null ならモデルの無い一覧で始める
   * @param webDir 画面の web/dist。null なら画面を配らない
   */
  @Named(
      value = "serve",
      doc = "Start the HTTP server that takes analyses (stops on SIGTERM or SIGINT)")
  public record Serve(
      @Key(doc = "Address to bind", value = "127.0.0.1") String host,
      @Key(doc = "Port to bind", value = "8080") @Range(min = 1, max = 65535) int port,
      @Key(
              doc = "Public origin (http(s)://host[:port]; http://host:port if absent)",
              presence = Presence.ABSENT)
          String origin,
      @Key(doc = "models.json (an empty catalog if absent)", presence = Presence.ABSENT)
          Path models,
      @Key(doc = "Where analysis results are stored", value = "reviewer-data") Path dataDir,
      @Key(doc = "web/dist of the UI (UI paths return 404 if absent)", presence = Presence.ABSENT)
          Path webDir)
      implements ReviewerCommand {

    public Serve {
      if (host.isBlank()) throw new InvalidSetting("host", "must not be blank");
      if (origin == null && WILDCARD_HOSTS.contains(host))
        throw new InvalidSetting(
            "origin",
            "is required when host is the wildcard address "
                + host
                + " (give the URL that browsers open)");
      if (origin != null)
        try {
          ServerConfig.parseOrigin(origin);
        } catch (IllegalArgumentException invalid) {
          throw new InvalidSetting("origin", "expected http(s)://host[:port]");
        }
    }

    ServerConfig config() {
      return new ServerConfig(
          host, port, origin == null ? null : ServerConfig.parseOrigin(origin), webDir);
    }

    @Override
    public Outcome run(Context<ReviewerSettings> context) throws IOException, InterruptedException {
      ReviewerSettings settings = context.settings().value();
      limitConnections(settings.server());
      ServerConfig config = config();
      Signals signals = context.signals();
      try (Reviewer reviewer = Reviewer.open(dataDir, models, ModelFamilies.load(), settings);
          var http = new HttpReviewer(config, reviewer.operations())) {
        LOG.info("Epsilon AI Reviewer started at {}", config.publicOrigin(http.port()));
        while (!signals.requested()) Thread.sleep(STOP_CHECK_MILLIS);
      }
      return Outcome.ok("served at " + config.publicOrigin(port) + " until " + signals.reason());
    }

    /** JDK の HTTP サーバは、最初に作られるときにこれらのプロパティを読む。 */
    private static void limitConnections(ReviewerSettings.Server server) {
      Map.of(
              "maxReqTime", server.requestSeconds(),
              "maxRspTime", server.responseSeconds(),
              "maxConnections", server.maxConnections())
          .forEach(
              (name, value) ->
                  System.setProperty("sun.net.httpserver." + name, Integer.toString(value)));
    }
  }

  /**
   * デスクトップアプリの子プロセスとして動く。標準入出力でフレームをやり取りし、標準入力が閉じられたら終わる。
   *
   * @param models 同梱の models.json
   */
  @Named(
      value = "engine",
      doc =
          "Take operations as framed stdin/stdout messages, as a child process of the desktop app")
  public record Engine(
      @Key(doc = "Where analysis results are stored", presence = Presence.REQUIRED) Path dataDir,
      @Key(doc = "Bundled models.json", presence = Presence.REQUIRED) Path models)
      implements ReviewerCommand {

    @Override
    public Outcome run(Context<ReviewerSettings> context) throws IOException {
      Reviewer reviewer;
      try {
        reviewer = Reviewer.open(dataDir, models, ModelFamilies.load(), context.settings().value());
      } catch (ReviewerException refused) {
        LOG.error("Could not start the reviewer engine: {}", refused.getMessage());
        return failed(context, ErrorBody.of(refused));
      } catch (SettingsException invalid) {
        invalid.problems().forEach(LOG::error);
        return failed(
            context,
            ErrorBody.of(ErrorCode.INVALID_REQUEST, String.join("; ", invalid.problems())));
      } catch (IOException | RuntimeException failure) {
        LOG.error("Could not start the reviewer engine", failure);
        return failed(context, ErrorBody.of(ErrorCode.SERVER_ERROR));
      }
      try (reviewer) {
        Frame.ready().write(context.out());
        new StdioHost(reviewer.operations(), System.in, context.out()).run();
      }
      return Outcome.ok("standard input closed");
    }

    private static Outcome failed(Context<?> context, ErrorBody error) throws IOException {
      Frame.failed(error).write(context.out());
      return new Outcome(Exit.FAILED, "the engine could not start: " + error.code());
    }
  }

  /** Reviewer のアプリの定義。 */
  public static Application<ReviewerSettings> application() {
    return Application.of("reviewer", ReviewerSettings.class, List.of(ReviewerCommand.class));
  }

  /** コマンドを 1 つ実行し、その終了コードで JVM を終える。 */
  public static void main(String[] arguments) {
    App.main(application(), arguments);
  }
}
