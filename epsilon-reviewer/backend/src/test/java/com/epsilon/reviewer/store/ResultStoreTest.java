package com.epsilon.reviewer.store;

import com.epsilon.reviewer.TestFolder;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.document.ResultMeta;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.json.StrictRecords;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.testng.Assert;
import org.testng.annotations.AfterMethod;
import org.testng.annotations.BeforeMethod;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

public class ResultStoreTest {
  private static final OwnerId OWNER = TestReviewer.OWNER;
  private static final OwnerId OTHER = TestReviewer.OTHER;
  private static final byte[] DOCUMENT = bytes("{\"format\":7}");
  private static final byte[] RECORD = bytes("<mjloggm/>");
  private static final String EARLY = "2026-09-15T12:00:00Z";
  private static final String LATE = "2026-09-15T12:00:00.001Z";

  private TestFolder folder;
  private ResultStore store;

  @BeforeMethod
  public void create() throws IOException {
    folder = TestFolder.create();
    store = ResultStore.open(folder.path());
  }

  @AfterMethod(alwaysRun = true)
  public void delete() {
    store.close();
    folder.close();
  }

  @Test
  public void resultsAreKeptAcrossRestarts() throws IOException {
    ResultId early = save(OWNER, EARLY, RECORD);
    ResultId late = save(OWNER, LATE, TestRecords.gzip(RECORD));
    save(OTHER, EARLY, RECORD);
    for (int start = 0; start < 2; start++) {
      Assert.assertEquals(
          store.history(OWNER).stream().map(ResultMeta::resultId).toList(),
          List.of(late.value(), early.value()));
      for (ResultId id : List.of(early, late)) {
        StoredResult result = store.find(OWNER, id);
        Assert.assertEquals(TestRecords.gunzip(result.document()), DOCUMENT);
        Assert.assertEquals(result.record(), RECORD);
      }
      reopen();
    }
  }

  /** 保存した結果は、後のバージョンでも開けるように、同じ名前と形で置く。 */
  @Test
  public void theFilesHaveAFixedForm() throws IOException {
    ResultId id = save(OWNER, EARLY, RECORD);
    Assert.assertEquals(
        folder.names("results/" + id.value()), List.of("meta.json", "record.gz", "result.json.gz"));
    Assert.assertEquals(
        Files.readString(folder.path().resolve("results/" + id.value() + "/meta.json")),
        meta(id, OWNER, EARLY));
  }

  @Test
  public void aResultBelongsToItsOwnerButIsSharedById() {
    ResultId id = save(OWNER, EARLY, RECORD);
    TestReviewer.refused(ErrorCode.RESULT_NOT_FOUND, () -> store.find(OTHER, id));
    TestReviewer.refused(ErrorCode.RESULT_NOT_FOUND, () -> store.delete(OTHER, id));
    Assert.assertEquals(store.shared(id).meta(), store.find(OWNER, id).meta());
  }

  /** 開いていた結果も、消した後は読めない。 */
  @Test
  public void aDeletedResultIsGoneEverywhere() {
    ResultId id = save(OWNER, EARLY, RECORD);
    StoredResult opened = store.find(OWNER, id);
    StoredResult shared = store.shared(id);
    store.delete(OWNER, id);
    Assert.assertEquals(store.history(OWNER), List.of());
    TestReviewer.refused(ErrorCode.RESULT_NOT_FOUND, () -> store.find(OWNER, id));
    TestReviewer.refused(ErrorCode.SHARE_NOT_FOUND, () -> store.shared(id));
    TestReviewer.refused(ErrorCode.RESULT_NOT_FOUND, opened::document);
    TestReviewer.refused(ErrorCode.SHARE_NOT_FOUND, shared::record);
    Assert.assertEquals(folder.names("results"), List.of());
    Assert.assertEquals(folder.names("trash"), List.of());
  }

  @Test
  public void anUncommittedDraftLeavesNothing() throws IOException {
    try (ResultDraft draft = store.draft(ResultId.random())) {
      draft.document().write(DOCUMENT);
    }
    Assert.assertEquals(folder.names("staging"), List.of());
    Assert.assertEquals(folder.names("results"), List.of());
  }

  @Test
  public void oneReviewerUsesTheFolderAtATime() throws IOException {
    TestReviewer.refused(ErrorCode.DATA_LOCKED, () -> ResultStore.open(folder.path()));
    store.close();
    store = ResultStore.open(folder.path());
  }

  /** 途中で終わったときの残りは消すが、ユーザーが置いた物は消さない。 */
  @Test
  public void openingRemovesOnlyItsOwnLeftovers() throws IOException {
    String id = ResultId.random().value();
    String kept = ResultId.random().value();
    folder.write("staging/" + id + "/result.json.gz", DOCUMENT);
    folder.write("trash/" + id + "/meta.json", "{}");
    folder.write("trash/" + kept + "/photo.jpg", "photo");
    folder.write("staging/notes/meta.json", "{}");
    folder.write("results/notes/meta.json", "{}");
    reopen();
    Assert.assertEquals(folder.names("staging"), List.of("notes"));
    Assert.assertEquals(folder.names("trash"), List.of(kept));
    Assert.assertEquals(folder.names("trash/" + kept), List.of("photo.jpg"));
    Assert.assertEquals(folder.names("results/notes"), List.of("meta.json"));
  }

  @DataProvider
  public Object[][] misshapen() {
    return new Object[][] {
      {"\"format\":7", "\"format\":6", "Unsupported format 6."},
      {EARLY, "yesterday", "yesterday"},
      {"\"record\":{", "\"extra\":1,\"record\":{", "unknown field: extra"},
      {"\"roundCount\":8", "\"roundCount\":\"8\"", "record.roundCount must be an integer."}
    };
  }

  /** 形の合わない結果は、履歴に出さず、開こうとしたオーナーにだけ理由を伝える。 */
  @Test(dataProvider = "misshapen")
  public void aMisshapenResultTellsItsOwnerWhy(String text, String wrong, String reason)
      throws IOException {
    ResultId id = ResultId.random();
    folder.write(
        "results/" + id.value() + "/meta.json", meta(id, OWNER, EARLY).replace(text, wrong));
    reopen();
    Assert.assertEquals(store.history(OWNER), List.of());
    ReviewerException refused =
        TestReviewer.refused(ErrorCode.INVALID_RESULT, () -> store.find(OWNER, id));
    Assert.assertTrue(refused.getMessage().contains(reason), refused.getMessage());
    TestReviewer.refused(ErrorCode.RESULT_NOT_FOUND, () -> store.find(OTHER, id));
  }

  @DataProvider
  public Object[][] unowned() {
    ResultId id = ResultId.random();
    String meta = meta(id, OWNER, EARLY);
    return new Object[][] {
      {id, "{"},
      {id, meta.replace(id.value(), ResultId.random().value())},
      {id, meta.replace("\"owner\"", "\"user\"")},
      {id, meta.replace(OWNER.value(), "../" + OWNER.value())},
      {id, " ".repeat(64 * 1024) + meta}
    };
  }

  @Test(dataProvider = "unowned")
  public void aResultWithoutAnOwnerIsSkippedButKept(ResultId id, String meta) throws IOException {
    folder.write("results/" + id.value() + "/meta.json", meta);
    reopen();
    TestReviewer.refused(ErrorCode.SHARE_NOT_FOUND, () -> store.shared(id));
    Assert.assertEquals(folder.names("results/" + id.value()), List.of("meta.json"));
  }

  @Test
  public void exportReplacesTheFile() throws IOException {
    StoredResult result = store.find(OWNER, save(OWNER, EARLY, RECORD));
    Path target = folder.write("exports/result.json.gz", "before");
    result.export(target);
    Assert.assertEquals(Files.readAllBytes(target), result.document());
    Assert.assertEquals(folder.names("exports"), List.of("result.json.gz"));
    for (Path wrong : List.of(Path.of("result.json.gz"), folder.path().resolve("none/result.gz")))
      TestReviewer.refused(ErrorCode.INVALID_REQUEST, () -> result.export(wrong));
  }

  private void reopen() throws IOException {
    store.close();
    store = ResultStore.open(folder.path());
  }

  private ResultId save(OwnerId owner, String createdAt, byte[] record) {
    ResultId id = ResultId.random();
    try (ResultDraft draft = store.draft(id)) {
      draft.document().write(DOCUMENT);
      draft.commit(
          StrictRecords.read(TestReviewer.json(meta(id, owner, createdAt)), ResultMeta.class),
          record);
    } catch (IOException failure) {
      throw new UncheckedIOException(failure);
    }
    return id;
  }

  private static String meta(ResultId id, OwnerId owner, String createdAt) {
    return """
    {"format":7,"resultId":"%s","owner":"%s","createdAt":"%s",\
    "model":{"modelId":"four","revision":"r1","displayName":"Four","version":"1"},\
    "record":{"source":"tenhou","names":["東","南","西","北"],\
    "finalScores":[40000,30000,20000,10000],"roundCount":8}}\
    """
        .formatted(id.value(), owner.value(), createdAt);
  }

  private static byte[] bytes(String text) {
    return text.getBytes(StandardCharsets.UTF_8);
  }
}
