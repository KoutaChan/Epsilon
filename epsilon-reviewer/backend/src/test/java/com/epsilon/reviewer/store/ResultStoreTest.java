package com.epsilon.reviewer.store;

import com.epsilon.reviewer.TestFiles;
import com.epsilon.reviewer.document.ModelInfo;
import com.epsilon.reviewer.document.RecordSummary;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.json.Json;
import com.google.gson.JsonParser;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

/**
 * 結果の保存先を確かめる。保存した結果は新しい順に並び、再起動の後も残り、オーナーごとに分かれる。削除した結果は
 * すぐ見えなくなり、ファイルも残らない。読めない meta は飛ばし、staging と trash の掃除では保存先が書いた物だけを消す。
 * ほかに、書き出し、捨てた下書き、同じフォルダーのロックも確かめる。
 */
public class ResultStoreTest {
  private static final OwnerId OWNER = OwnerId.fromCookieKey("A".repeat(43));
  private static final OwnerId OTHER = OwnerId.fromCookieKey("B".repeat(43));
  private Path directory;

  @BeforeMethod
  public void create() {
    directory = TestFiles.directory("reviewer-store-");
  }

  @AfterMethod(alwaysRun = true)
  public void delete() {
    TestFiles.delete(directory);
  }

  @Test
  public void committedResultsAreIndexedNewestFirstAndSurviveARestart() throws IOException {
    ResultId older;
    ResultId newer;
    try (ResultStore store = ResultStore.open(directory)) {
      older = save(store, OWNER, "2026-11-04T00:00:00Z", bytes("plain record"));
      newer = save(store, OWNER, "2026-11-04T00:00:00.500Z", gzip("gzip record"));
      save(store, OTHER, "2026-11-04T00:00:01Z", bytes("other"));
      assertHistory(store, newer, older);
    }
    try (ResultStore store = ResultStore.open(directory)) {
      assertHistory(store, newer, older);
      ResultMeta meta = store.find(OWNER, older);
      Assert.assertEquals(text(store.readRecord(meta)), "plain record");
      Assert.assertEquals(text(store.readRecord(store.find(OWNER, newer))), "gzip record");
      Path record = directory.resolve(Path.of("results", older.value(), "record.gz"));
      byte[] stored = Files.readAllBytes(record);
      Assert.assertEquals(stored[0] & 0xff, 0x1f);
      Assert.assertEquals(stored[1] & 0xff, 0x8b);
      Assert.assertEquals(
          Files.readAllBytes(directory.resolve(Path.of("results", newer.value(), "record.gz"))),
          gzip("gzip record"));
      Assert.assertEquals(
          new String(
              gunzip(store.readDocument(meta, ErrorCode.RESULT_NOT_FOUND)), StandardCharsets.UTF_8),
          "{\"format\":7}");
      Assert.assertEquals(store.findShared(older), meta);
      refused(() -> store.find(OTHER, older), ErrorCode.RESULT_NOT_FOUND);
      refused(() -> store.findShared(ResultId.random()), ErrorCode.SHARE_NOT_FOUND);
    }
  }

  /**
   * 保存先のファイルの形は、前に保存した結果を読み続けるための約束。commit は meta.json を決まったフィールドの並びで書く。同じ形で
   * 手で置いた 1 件（results/&lt;id&gt;/ の result.json.gz・record.gz・meta.json）も、開いたときにインデックスに入り、そのまま読める。
   */
  @Test
  public void storedFilesKeepTheirLayoutAndFieldOrder() throws IOException {
    ResultId saved;
    try (ResultStore store = ResultStore.open(directory)) {
      saved = save(store, OWNER, "2026-11-04T00:00:00Z", bytes("record"));
    }
    Assert.assertEquals(
        Files.readString(directory.resolve(Path.of("results", saved.value(), "meta.json"))),
        metaJson(saved, "2026-11-04T00:00:00Z"));
    ResultId placed = ResultId.random();
    Path folder = Files.createDirectories(directory.resolve(Path.of("results", placed.value())));
    Files.write(folder.resolve("result.json.gz"), gzip("{\"format\":7}"));
    Files.write(folder.resolve("record.gz"), gzip("placed record"));
    Files.writeString(folder.resolve("meta.json"), metaJson(placed, "2026-11-05T00:00:00.123Z"));
    try (ResultStore store = ResultStore.open(directory)) {
      assertHistory(store, placed, saved);
      ResultMeta meta = store.find(OWNER, placed);
      Assert.assertEquals(text(Json.write(meta)), metaJson(placed, "2026-11-05T00:00:00.123Z"));
      Assert.assertEquals(text(store.readRecord(meta)), "placed record");
      Assert.assertEquals(
          text(gunzip(store.readDocument(meta, ErrorCode.RESULT_NOT_FOUND))), "{\"format\":7}");
      Assert.assertEquals(store.findShared(placed), meta);
    }
  }

  @Test
  public void invalidResultMetadataReportsTheMissingFieldToAuthorizedReaders() throws IOException {
    ResultId id;
    try (ResultStore store = ResultStore.open(directory)) {
      id = save(store, OWNER, "2026-11-04T00:00:00Z", bytes("record"));
    }
    Path path = directory.resolve(Path.of("results", id.value(), "meta.json"));
    var json = JsonParser.parseString(Files.readString(path)).getAsJsonObject();
    json.getAsJsonObject("record").remove("finalScores");
    Files.writeString(path, json.toString());
    try (ResultStore store = ResultStore.open(directory)) {
      for (var read :
          List.<Assert.ThrowingRunnable>of(
              () -> store.find(OWNER, id), () -> store.findShared(id))) {
        var error = Assert.expectThrows(ReviewerException.class, read);
        Assert.assertEquals(error.code(), ErrorCode.INVALID_RESULT);
        Assert.assertTrue(error.getMessage().contains("record.finalScores"), error.getMessage());
      }
      refused(() -> store.find(OTHER, id), ErrorCode.RESULT_NOT_FOUND);
    }
  }

  @Test
  public void deletionHidesTheResultAtOnceAndLeavesNoFiles() throws IOException {
    try (ResultStore store = ResultStore.open(directory)) {
      ResultId id = save(store, OWNER, "2026-11-04T00:00:00Z", bytes("record"));
      ResultMeta meta = store.find(OWNER, id);
      refused(() -> store.delete(OTHER, id), ErrorCode.RESULT_NOT_FOUND);
      store.delete(OWNER, id);
      refused(() -> store.find(OWNER, id), ErrorCode.RESULT_NOT_FOUND);
      refused(() -> store.findShared(id), ErrorCode.SHARE_NOT_FOUND);
      refused(() -> store.readDocument(meta, ErrorCode.SHARE_NOT_FOUND), ErrorCode.SHARE_NOT_FOUND);
      refused(() -> store.readRecord(meta), ErrorCode.RESULT_NOT_FOUND);
      Assert.assertTrue(store.history(OWNER).isEmpty());
      Assert.assertFalse(Files.exists(directory.resolve(Path.of("results", id.value()))));
      try (var trash = Files.list(directory.resolve("trash"))) {
        Assert.assertEquals(trash.count(), 0L);
      }
    }
  }

  @Test
  public void unreadableEntriesAreSkippedAndCleaningKeepsWhatTheStoreDidNotWrite()
      throws IOException {
    ResultId good;
    try (ResultStore store = ResultStore.open(directory)) {
      good = save(store, OWNER, "2026-11-04T00:00:00Z", bytes("record"));
    }
    Path broken =
        Files.createDirectories(directory.resolve(Path.of("results", ResultId.random().value())));
    Files.writeString(broken.resolve("meta.json"), "{not json");
    Path foreign = Files.createDirectories(directory.resolve(Path.of("results", "notes")));
    Path staged = entry("staging", "result.json.gz");
    Path trashed = entry("trash", "meta.json");
    Path mixed = entry("trash", "record.gz");
    Files.writeString(mixed.resolve("notes.txt"), "mine");
    Path userFolder = Files.createDirectories(directory.resolve(Path.of("staging", "partial")));
    Files.writeString(userFolder.resolve("result.json.gz"), "mine");
    Path userFile = directory.resolve(Path.of("trash", ResultId.random().value()));
    Files.writeString(userFile, "mine");
    try (ResultStore store = ResultStore.open(directory)) {
      Assert.assertEquals(store.history(OWNER).size(), 1);
      Assert.assertEquals(store.find(OWNER, good).resultId(), good.value());
      Assert.assertTrue(Files.exists(broken), "unreadable results stay on disk");
      Assert.assertTrue(Files.exists(foreign));
      Assert.assertFalse(Files.exists(staged));
      Assert.assertFalse(Files.exists(trashed));
      Assert.assertEquals(names(mixed), List.of("notes.txt"));
      Assert.assertEquals(names(userFolder), List.of("result.json.gz"));
      Assert.assertTrue(Files.isRegularFile(userFile));
      Path late = entry("trash", "result.json.gz");
      store.sweep();
      Assert.assertFalse(Files.exists(late));
      Assert.assertEquals(names(mixed), List.of("notes.txt"));
    }
  }

  /**
   * meta.json は、起動時にインデックスへ読める大きさまでしか保存しない。ちょうど上限の大きさの結果は再起動の後も残る。1 バイトでも超える
   * 結果は確定で断り、フォルダーを残さない。
   */
  @Test
  public void aMetaTooLargeToIndexIsRefusedAtCommit() throws IOException {
    int limit = 64 * 1024;
    ResultId kept = ResultId.random();
    ResultId refused = ResultId.random();
    String filling = "x".repeat(limit - Json.write(meta(kept, "")).length);
    Assert.assertEquals(Json.write(meta(kept, filling)).length, limit);
    try (ResultStore store = ResultStore.open(directory)) {
      try (ResultDraft draft = draft(store, kept)) {
        store.commit(draft, meta(kept, filling));
      }
      try (ResultDraft draft = draft(store, refused)) {
        IOException failure =
            Assert.expectThrows(
                IOException.class, () -> store.commit(draft, meta(refused, filling + "x")));
        Assert.assertEquals(failure.getMessage(), "meta.json is too large.");
      }
      refused(() -> store.find(OWNER, refused), ErrorCode.RESULT_NOT_FOUND);
      assertHistory(store, kept);
    }
    Assert.assertEquals(names(directory.resolve("results")), List.of(kept.value()));
    Assert.assertEquals(names(directory.resolve("staging")), List.of());
    try (ResultStore store = ResultStore.open(directory)) {
      assertHistory(store, kept);
      Assert.assertEquals(store.find(OWNER, kept).record().names().getFirst(), filling);
    }
  }

  @Test
  public void exportReplacesTheTargetAndDraftsAreDiscarded() throws IOException {
    try (ResultStore store = ResultStore.open(directory)) {
      ResultId id = save(store, OWNER, "2026-11-04T00:00:00Z", bytes("record"));
      Path target = directory.resolve("export.epsilon-reviewer.json.gz");
      Files.writeString(target, "old");
      Path userTemporary = directory.resolve("export.epsilon-reviewer.json.gz.tmp");
      Files.writeString(userTemporary, "mine");
      store.export(OWNER, id, target);
      Assert.assertEquals(
          Files.readAllBytes(target),
          store.readDocument(store.find(OWNER, id), ErrorCode.RESULT_NOT_FOUND));
      Assert.assertEquals(Files.readString(userTemporary), "mine");
      Assert.assertEquals(
          names(directory),
          List.of(
              "export.epsilon-reviewer.json.gz",
              "export.epsilon-reviewer.json.gz.tmp",
              "results",
              "reviewer.lock",
              "staging",
              "trash"));
      Path relative = Path.of("relative.json.gz");
      refused(() -> store.export(OWNER, id, relative), ErrorCode.INVALID_REQUEST);
      refused(() -> store.export(OTHER, id, target), ErrorCode.RESULT_NOT_FOUND);
      ResultId discarded = ResultId.random();
      try (ResultDraft draft = store.draft(discarded)) {
        draft.document().write(1);
      }
      Assert.assertFalse(Files.exists(directory.resolve(Path.of("staging", discarded.value()))));
      refused(() -> store.find(OWNER, discarded), ErrorCode.RESULT_NOT_FOUND);
    }
  }

  @Test
  public void aSecondReviewerCannotOpenTheSameDirectory() throws IOException {
    try (ResultStore store = ResultStore.open(directory)) {
      refused(() -> ResultStore.open(directory), ErrorCode.DATA_LOCKED);
    }
    ResultStore.open(directory).close();
  }

  private static ResultId save(ResultStore store, OwnerId owner, String createdAt, byte[] record)
      throws IOException {
    ResultId id = ResultId.random();
    try (ResultDraft draft = store.draft(id)) {
      try (var document = draft.document()) {
        document.write("{\"format\":7}".getBytes(StandardCharsets.UTF_8));
      }
      draft.record(record);
      store.commit(
          draft,
          new ResultMeta(
              7,
              id.value(),
              owner.value(),
              createdAt,
              new ModelInfo("fixture", "r1", "Fixture", "1"),
              new RecordSummary(
                  "tenhou", List.of("A", "B", "C", "D"), List.of(25000, 25000, 25000, 25000), 1)));
    }
    return id;
  }

  /** 文書と牌譜を書き終えた下書き。 */
  private static ResultDraft draft(ResultStore store, ResultId id) throws IOException {
    ResultDraft draft = store.draft(id);
    try (var document = draft.document()) {
      document.write("{\"format\":7}".getBytes(StandardCharsets.UTF_8));
    }
    draft.record(bytes("record"));
    return draft;
  }

  /** {@link #save} の結果の meta.json（オーナーは OWNER）を、保存先が書く並びのまま文字列で書いたもの。 */
  private static String metaJson(ResultId id, String createdAt) {
    return "{\"format\":7,\"resultId\":\""
        + id.value()
        + "\",\"owner\":\""
        + OWNER.value()
        + "\",\"createdAt\":\""
        + createdAt
        + "\",\"model\":{\"modelId\":\"fixture\",\"revision\":\"r1\",\"displayName\":\"Fixture\","
        + "\"version\":\"1\"},\"record\":{\"source\":\"tenhou\",\"names\":[\"A\",\"B\",\"C\",\"D\"],"
        + "\"finalScores\":[25000,25000,25000,25000],\"roundCount\":1}}";
  }

  /** 1 人目の名前だけを変えた meta。 */
  private static ResultMeta meta(ResultId id, String name) {
    return new ResultMeta(
        7,
        id.value(),
        OWNER.value(),
        "2026-11-04T00:00:00Z",
        new ModelInfo("fixture", "r1", "Fixture", "1"),
        new RecordSummary(
            "tenhou", List.of(name, "B", "C", "D"), List.of(25000, 25000, 25000, 25000), 1));
  }

  /** 保存先が作るのと同じ形の 1 件を置く。UUID の名前のフォルダーに、保存のファイルが 1 つ入る。 */
  private Path entry(String folder, String file) throws IOException {
    Path entry =
        Files.createDirectories(directory.resolve(Path.of(folder, ResultId.random().value())));
    Files.writeString(entry.resolve(file), "partial");
    return entry;
  }

  private static List<String> names(Path folder) throws IOException {
    try (var entries = Files.list(folder)) {
      return entries.map(path -> path.getFileName().toString()).sorted().toList();
    }
  }

  private static void assertHistory(ResultStore store, ResultId... expected) {
    Assert.assertEquals(
        store.history(OWNER).stream().map(ResultMeta::resultId).toList(),
        List.of(expected).stream().map(ResultId::value).toList());
  }

  private static void refused(Assert.ThrowingRunnable action, ErrorCode code) {
    ReviewerException failure = Assert.expectThrows(ReviewerException.class, action);
    Assert.assertEquals(failure.code(), code);
  }

  private static byte[] gzip(String text) throws IOException {
    var bytes = new ByteArrayOutputStream();
    try (var out = new GZIPOutputStream(bytes)) {
      out.write(text.getBytes(StandardCharsets.UTF_8));
    }
    return bytes.toByteArray();
  }

  private static byte[] bytes(String text) {
    return text.getBytes(StandardCharsets.UTF_8);
  }

  private static String text(byte[] bytes) {
    return new String(bytes, StandardCharsets.UTF_8);
  }

  private static byte[] gunzip(byte[] gzip) throws IOException {
    try (var in = new GZIPInputStream(new ByteArrayInputStream(gzip))) {
      return in.readAllBytes();
    }
  }
}
