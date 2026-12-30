package com.epsilon.reviewer.stdio;

import com.epsilon.mahjong.rules.Variant;
import com.epsilon.reviewer.Gate;
import com.epsilon.reviewer.TestRecords;
import com.epsilon.reviewer.TestReviewer;
import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.json.Json;
import com.google.gson.JsonObject;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import java.util.Optional;
import org.testng.Assert;
import org.testng.annotations.AfterClass;
import org.testng.annotations.BeforeClass;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** デスクトップアプリとのフレームのやり取り。 */
public class StdioHostTest {
  private TestReviewer reviewer;

  @BeforeClass
  public void open() {
    reviewer = new TestReviewer();
  }

  @AfterClass(alwaysRun = true)
  public void close() {
    reviewer.close();
  }

  @Test
  public void aFrameIsWrittenAsLengthsHeaderAndBody() throws IOException {
    var frame = new Frame(TestReviewer.json("{'a':'牌'}"), new byte[] {1, 2, 3});
    byte[] bytes = bytes(frame, Frame.ready());
    Assert.assertEquals(
        HexFormat.of().formatHex(bytes, 0, 22), "0000000b7b2261223a22e7898c227d00000003010203");
    var in = new ByteArrayInputStream(bytes);
    Frame read = Frame.read(in).orElseThrow();
    Assert.assertEquals(read.header(), frame.header());
    Assert.assertEquals(read.body(), frame.body());
    Assert.assertEquals(Frame.read(in).orElseThrow().header().toString(), "{\"event\":\"ready\"}");
    Assert.assertTrue(Frame.read(in).isEmpty());
  }

  @DataProvider
  public Object[][] broken() throws IOException {
    byte[] whole = bytes(new Frame(TestReviewer.json("{'id':1}"), new byte[] {1, 2, 3}));
    return new Object[][] {
      {Arrays.copyOf(whole, 3)},
      {Arrays.copyOf(whole, 8)},
      {Arrays.copyOf(whole, whole.length - 1)},
      {ByteBuffer.allocate(8).putInt(Frame.HEADER_LIMIT + 1).array()},
      {ByteBuffer.allocate(8).putInt(-1).array()},
      {ByteBuffer.allocate(10).putInt(2).put(utf8("[]")).array()},
      {bytes(request(0, "models", "{}"))},
      {bytes(Frame.of(TestReviewer.json("{'command':'models','request':{}}")))}
    };
  }

  /** フレームの切れ目や応答の返し先が分からなくなったら、続けずに終わる。 */
  @Test(dataProvider = "broken")
  public void aBrokenStreamEndsTheHost(byte[] input) {
    Assert.expectThrows(IOException.class, () -> host(input, new ByteArrayOutputStream()).run());
  }

  @Test
  public void aRecordIsAnalysedOverFrames() throws IOException {
    byte[] record = TestRecords.played(Variant.TENHOU_3P, 0);
    Frame imported = only(new Frame(request(1, "importBytes", "{}").header(), record));
    String recordId = imported.header().getAsJsonObject("response").get("recordId").getAsString();
    JsonObject started =
        only(request(
                2,
                "startAnalysis",
                "{'recordId':'%s','modelId':'three','revision':'r1'}".formatted(recordId)))
            .header()
            .getAsJsonObject("response");
    String job = "{'jobId':'%s'}".formatted(started.get("jobId").getAsString());
    String resultId =
        TestReviewer.await(() -> reviewer.call(OwnerId.LOCAL, "job", job))
            .get("resultId")
            .getAsString();
    String result = "{'resultId':'%s'}".formatted(resultId);
    Frame document = only(request(3, "result", result));
    Assert.assertEquals(document.header().toString(), "{\"id\":3,\"ok\":true}");
    Assert.assertEquals(
        TestReviewer.json(TestRecords.gunzip(document.body())).get("resultId").getAsString(),
        resultId);
    Path target = reviewer.folder.path().resolve("exported.json.gz");
    JsonObject export = TestReviewer.json(result);
    export.addProperty("path", target.toString());
    only(request(4, "exportResult", export.toString()));
    Assert.assertEquals(Files.readAllBytes(target), document.body());
  }

  @DataProvider
  public Object[][] refused() {
    return new Object[][] {
      {request(7, "nothing", "{}"), "invalid_request", "Unknown command: nothing."},
      {request(7, "shareLink", "{}"), "invalid_request", "Unknown command: shareLink."},
      {
        new Frame(request(7, "models", "{}").header(), new byte[1]),
        "invalid_request",
        "models takes no body."
      },
      {
        Frame.of(TestReviewer.json("{'id':7,'command':'models'}")),
        "invalid_request",
        "request must be an object."
      },
      {request(7, "models", "{'x':1}"), "invalid_request", "The request has an unknown field: x."},
      {request(7, "job", "{'jobId':'x'}"), "job_not_found", ErrorCode.JOB_NOT_FOUND.message()}
    };
  }

  @Test(dataProvider = "refused")
  public void aRefusalNamesTheProblem(Frame request, String code, String message)
      throws IOException {
    JsonObject expected = TestReviewer.json("{'id':7,'ok':false}");
    expected.add("error", Json.GSON.toJsonTree(new ErrorBody(code, message)));
    Assert.assertEquals(only(request).header(), expected);
  }

  /** 時間のかかる要求を待たずに、後の要求に応答する。 */
  @Test
  public void repliesComeAsTheyFinish() throws IOException {
    String resultId =
        reviewer.analyze(
            OwnerId.LOCAL, TestRecords.played(Variant.TENHOU_4P, 0), TestReviewer.FOUR);
    var evaluating = new Gate();
    reviewer.family.evaluating = evaluating;
    var out =
        new ByteArrayOutputStream() {
          @Override
          public void flush() {
            evaluating.open();
          }
        };
    host(
            bytes(
                request(
                    1,
                    "scenario",
                    "{'resultId':'%s','round':0,'eventIndex':2,'seat':0,'edits':{}}"
                        .formatted(resultId)),
                request(2, "models", "{}")),
            out)
        .run();
    reviewer.family.evaluating = () -> {};
    Assert.assertEquals(
        frames(out.toByteArray()).stream()
            .map(reply -> reply.header().get("id").getAsInt())
            .toList(),
        List.of(2, 1));
  }

  /** 要求を 1 つだけ送り、その応答を返す。 */
  private Frame only(Frame request) throws IOException {
    var out = new ByteArrayOutputStream();
    host(bytes(request), out).run();
    List<Frame> replies = frames(out.toByteArray());
    Assert.assertEquals(replies.size(), 1);
    return replies.getFirst();
  }

  private StdioHost host(byte[] input, OutputStream out) {
    return new StdioHost(reviewer.operations(), new ByteArrayInputStream(input), out);
  }

  private static Frame request(long id, String command, String request) {
    JsonObject header = new JsonObject();
    header.addProperty("id", id);
    header.addProperty("command", command);
    header.add("request", TestReviewer.json(request));
    return Frame.of(header);
  }

  private static byte[] bytes(Frame... frames) throws IOException {
    var out = new ByteArrayOutputStream();
    for (Frame frame : frames) frame.write(out);
    return out.toByteArray();
  }

  private static List<Frame> frames(byte[] bytes) throws IOException {
    var in = new ByteArrayInputStream(bytes);
    List<Frame> frames = new ArrayList<>();
    for (Optional<Frame> frame = Frame.read(in); frame.isPresent(); frame = Frame.read(in))
      frames.add(frame.get());
    return frames;
  }

  private static byte[] utf8(String text) {
    return text.getBytes(StandardCharsets.UTF_8);
  }
}
