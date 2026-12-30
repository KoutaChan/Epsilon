package com.epsilon.reviewer;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.policy.Series;
import com.epsilon.agent.settings.Settings;
import com.epsilon.reviewer.api.Operations;
import com.epsilon.reviewer.api.Reply;
import com.epsilon.reviewer.api.Reviewer;
import com.epsilon.reviewer.api.ReviewerSettings;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.model.ModelKey;
import com.epsilon.reviewer.record.ImportedRecord;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Set;
import java.util.concurrent.locks.LockSupport;
import java.util.function.Supplier;
import org.testng.Assert;

/** テスト用のモデルを載せた Reviewer。操作は、画面と同じ名前と JSON で呼ぶ。 */
public final class TestReviewer implements AutoCloseable {
  public static final OwnerId OWNER = OwnerId.fromCookieKey("A".repeat(43));
  public static final OwnerId OTHER = OwnerId.fromCookieKey("B".repeat(43));

  /** 四人打ちのモデル。 */
  public static final ModelKey FOUR = new ModelKey("four", "r1");

  /** 三人打ちのモデル。 */
  public static final ModelKey THREE = new ModelKey("three", "r1");

  public static final ReviewerSettings SETTINGS =
      Settings.bind(ReviewerSettings.class, List.of()).value();

  private static final String MODELS =
      """
      {
        "models": [
          {
            "modelId": "four", "revision": "r1", "displayName": "Four", "version": "1",
            "series": "epsilon-prism", "variant": "TENHOU_4P", "checkpoint": "checkpoint"
          },
          {
            "modelId": "three", "revision": "r1", "displayName": "Three", "version": "1",
            "series": "epsilon-prism", "variant": "TENHOU_3P", "checkpoint": "checkpoint"
          }
        ],
        "defaultModels": [{"modelId": "four", "revision": "r1"}]
      }
      """;

  public final TestFolder folder = TestFolder.create();
  public final FixtureFamily family = new FixtureFamily(Series.PRISM);
  public final Path models = folder.write("models.json", MODELS);
  private final Reviewer reviewer;

  public TestReviewer() {
    folder.write("checkpoint/weights.bin", "weights");
    try {
      reviewer =
          Reviewer.open(
              folder.path().resolve("data"), models, ModelFamilies.of(List.of(family)), SETTINGS);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
  }

  public Operations operations() {
    return reviewer.operations();
  }

  /**
   * 操作を呼び、応答の JSON を読む。
   *
   * @param request 要求の JSON。文字列は ' で囲んでもよい
   * @return 応答の無い操作なら null
   */
  public JsonObject call(OwnerId owner, String operation, String request) {
    return switch (run(owner, operation, request, null)) {
      case Reply.Json(Object value) -> json(Json.write(value));
      case Reply.Empty() -> null;
      case Reply reply -> throw new AssertionError(operation + " replied " + reply);
    };
  }

  public Reply run(OwnerId owner, String operation, String request, byte[] body) {
    return operations().all().stream()
        .filter(candidate -> candidate.name().equals(operation))
        .findFirst()
        .orElseThrow()
        .run(owner, json(request), body, URI.create("http://reviewer.test"));
  }

  /** 牌譜を取り込み、解析が終わるのを待って、結果の id を返す。 */
  public String analyze(OwnerId owner, byte[] record, ModelKey model) {
    if (!(run(owner, "importBytes", "{}", record) instanceof Reply.Json(ImportedRecord imported)))
      throw new AssertionError("importBytes replied without a record.");
    String started =
        call(
                owner,
                "startAnalysis",
                "{'recordId':'%s','modelId':'%s','revision':'%s'}"
                    .formatted(imported.recordId(), model.modelId(), model.revision()))
            .get("jobId")
            .getAsString();
    JsonObject job = await(() -> call(owner, "job", "{'jobId':'%s'}".formatted(started)));
    if (!job.get("status").getAsString().equals("completed"))
      throw new AssertionError("The analysis failed: " + job);
    return job.get("resultId").getAsString();
  }

  /**
   * ジョブが終わるまで聞き続ける。
   *
   * @param poll ジョブの状態（JobSnapshot）を聞く
   */
  public static JsonObject await(Supplier<JsonObject> poll) {
    long deadline = System.nanoTime() + Duration.ofSeconds(30).toNanos();
    while (System.nanoTime() < deadline) {
      JsonObject job = poll.get();
      if (Set.of("completed", "failed", "cancelled").contains(job.get("status").getAsString()))
        return job;
      LockSupport.parkNanos(Duration.ofMillis(5).toNanos());
    }
    throw new AssertionError("The analysis did not finish.");
  }

  /** ' で囲んだ文字列も読む。 */
  public static JsonObject json(String text) {
    return JsonParser.parseString(text).getAsJsonObject();
  }

  public static JsonObject json(byte[] utf8) {
    return json(new String(utf8, StandardCharsets.UTF_8));
  }

  /** {@code action} が、このコードで断られることを確かめる。 */
  public static ReviewerException refused(ErrorCode code, Assert.ThrowingRunnable action) {
    ReviewerException refused = Assert.expectThrows(ReviewerException.class, action);
    Assert.assertEquals(refused.code(), code, refused.getMessage());
    return refused;
  }

  @Override
  public void close() {
    reviewer.close();
    folder.close();
  }
}
