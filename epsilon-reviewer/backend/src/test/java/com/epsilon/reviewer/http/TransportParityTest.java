package com.epsilon.reviewer.http;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.TestFiles;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.api.Reviewer;
import com.epsilon.reviewer.document.ResultReader;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.stdio.FrameReader;
import com.epsilon.reviewer.stdio.FrameWriter;
import com.epsilon.reviewer.stdio.StdioHost;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.channels.Channels;
import java.nio.channels.Pipe;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.Test;

/**
 * 同じリクエストへの応答が、HTTP の本文と stdio の response で同じ JSON の文字列になることを確かめる。フィールドの並び、数の十進表記、null の
 * フィールドを書くかどうかまで比べる。HTTP と stdio は別々の保存先で同じ牌譜を同じテスト用のモデルで解析するので、結果の id だけが違う。
 */
public class TransportParityTest {
  @Test
  public void theSameRequestGetsTheSameJsonOverHttpAndStdio() throws Exception {
    try (var server = TestServer.start();
        var stdio = StdioSession.open()) {
      ResultId id = server.reviewer.analyze(TestReviewer.OWNER, TestReviewer.FIXTURE);
      String local = stdio.analyze();
      String scenario = "/api/results/" + id.value() + "/scenario";
      ResultReader.Document document =
          ResultReader.decode(
              TestServer.body(
                  server.send(server.request("/api/results/" + id.value(), TestReviewer.OWNER))));

      Assert.assertEquals(
          stdio.call("models", "{}").get("response").toString(),
          server.send(server.request("/api/models", TestReviewer.OWNER)).body());

      ResultReader.Located discard = HttpApiTest.firstChoice(document);
      String unchanged = query(discard, "");
      JsonObject plain = stdio.call("scenario", withResult(local, unchanged));
      Assert.assertEquals(List.copyOf(plain.keySet()), List.of("id", "ok", "response"));
      Assert.assertEquals(
          plain.get("response").toString(),
          server.send(server.json(scenario, TestReviewer.OWNER, unchanged)).body());

      ResultReader.Located response =
          document.decisions().stream()
              .filter(located -> call(located.step()) >= 0)
              .findFirst()
              .orElseThrow();
      String called = query(response, ",\"call\":" + call(response.step()));
      String answer = server.send(server.json(scenario, TestReviewer.OWNER, called)).body();
      Assert.assertTrue(answer.contains("\"table\":{"), answer);
      Assert.assertTrue(answer.contains("\"draw\":null"), answer);
      Assert.assertEquals(
          stdio.call("scenario", withResult(local, called)).get("response").toString(), answer);

      String missing = "00000000-0000-4000-8000-000000000000";
      JsonObject refused = stdio.call("scenario", withResult(missing, unchanged));
      Assert.assertEquals(List.copyOf(refused.keySet()), List.of("id", "ok", "error"));
      Assert.assertEquals(
          "{\"error\":" + refused.get("error") + "}",
          server
              .send(
                  server.json(
                      "/api/results/" + missing + "/scenario", TestReviewer.OWNER, unchanged))
              .body());
    }
  }

  /** 何も変えないもしものリクエストの本文（HTTP の形）。{@code extra} は edits の後に足すフィールド。 */
  private static String query(ResultReader.Located decision, String extra) {
    return "{\"round\":"
        + decision.round()
        + ",\"eventIndex\":"
        + decision.step().eventIndex()
        + ",\"seat\":"
        + decision.step().actor()
        + ",\"edits\":{}"
        + extra
        + "}";
  }

  /** HTTP の形のリクエストに、stdio で要る resultId を足す。 */
  private static String withResult(String resultId, String query) {
    return "{\"resultId\":\"" + resultId + "\"," + query.substring(1);
  }

  /** 候補の中の最初のチーかポンの行動 ID。どちらも無ければ -1。 */
  private static int call(ResultReader.Step step) {
    for (int i = 0; i < step.candidates().size(); i++)
      if (step.type(i) == Action.Type.CHI || step.type(i) == Action.Type.PON)
        return step.actionId(i);
    return -1;
  }

  /** 自分の保存先で開いた Reviewer を stdio のホストで動かし、リクエストを 1 つずつ送って応答を待つ。 */
  private static final class StdioSession implements AutoCloseable {
    private final Path directory;
    private final Pipe requests;
    private final Thread host;
    private final FrameWriter out;
    private final FrameReader in;
    private long next = 1;

    private StdioSession(Path directory, Pipe requests, Pipe replies, StdioHost host) {
      this.directory = directory;
      this.requests = requests;
      out = new FrameWriter(Channels.newOutputStream(requests.sink()));
      in = new FrameReader(Channels.newInputStream(replies.source()));
      this.host =
          Thread.ofPlatform()
              .start(
                  () -> {
                    try {
                      host.run();
                    } catch (IOException failure) {
                      throw new UncheckedIOException(failure);
                    }
                  });
    }

    static StdioSession open() throws IOException {
      Path directory = TestFiles.directory("reviewer-parity-");
      try {
        Pipe requests = Pipe.open();
        Pipe replies = Pipe.open();
        var host =
            new StdioHost(
                Reviewer.open(TestReviewer.config(directory)),
                new FrameReader(Channels.newInputStream(requests.source())),
                new FrameWriter(Channels.newOutputStream(replies.sink())));
        return new StdioSession(directory, requests, replies, host);
      } catch (IOException | RuntimeException failure) {
        TestFiles.delete(directory);
        throw failure;
      }
    }

    /** 応答のヘッダー（{id, ok, response?} か {id, ok, error}）を返す。 */
    JsonObject call(String command, String request) throws IOException {
      return call(command, request, null);
    }

    JsonObject call(String command, String request, byte[] body) throws IOException {
      JsonObject header = new JsonObject();
      header.addProperty("id", next++);
      header.addProperty("command", command);
      header.add("request", JsonParser.parseString(request));
      out.write(header, body);
      return in.read().orElseThrow().header();
    }

    /** 自己対局の四人打ちの牌譜（種 0）を取り込んでテスト用のモデルで解析し、結果の id を返す。 */
    String analyze() throws IOException, InterruptedException {
      String recordId =
          call("importBytes", "{}", TestFiles.played(Variant.TENHOU_4P, 0))
              .getAsJsonObject("response")
              .get("recordId")
              .getAsString();
      String jobId =
          call(
                  "startAnalysis",
                  "{\"recordId\":\"" + recordId + "\",\"modelId\":\"fixture\",\"revision\":\"r1\"}")
              .getAsJsonObject("response")
              .get("jobId")
              .getAsString();
      long deadline = System.nanoTime() + Duration.ofSeconds(30).toNanos();
      while (System.nanoTime() < deadline) {
        JsonObject job = call("job", "{\"jobId\":\"" + jobId + "\"}").getAsJsonObject("response");
        if (job.get("status").getAsString().equals("completed"))
          return job.get("resultId").getAsString();
        Thread.sleep(20);
      }
      throw new AssertionError("The analysis did not complete before the deadline.");
    }

    @Override
    public void close() throws IOException, InterruptedException {
      requests.sink().close();
      host.join(Duration.ofSeconds(30));
      TestFiles.delete(directory);
    }
  }
}
