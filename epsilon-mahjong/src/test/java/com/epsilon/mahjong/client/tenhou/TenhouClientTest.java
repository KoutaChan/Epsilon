package com.epsilon.mahjong.client.tenhou;

import com.epsilon.mahjong.client.FakeTransport;
import com.epsilon.mahjong.client.Transport;
import com.epsilon.mahjong.io.tenhou.TenhouXml;
import com.epsilon.mahjong.record.RecordedGames;
import com.epsilon.mahjong.rules.Variant;
import java.io.IOException;
import java.net.SocketTimeoutException;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;

/** 天鳳のクライアントを、決まったメッセージを返す偽の接続で動かし、ログイン、卓の申し込み、対局中の返事を確かめる。 */
public class TenhouClientTest {

  private static final String HELO =
      "{\"tag\":\"HELO\",\"uname\":\"Epsilon\",\"auth\":\"20261107-0000\"}";

  private static final String GO = "<GO type=\"9\" lobby=\"0\"/>";

  @DataProvider
  public Object[][] silentPeers() {
    return new Object[][] {
      {List.of(), Duration.ofSeconds(30)},
      {List.of(HELO, GO), Duration.ofMinutes(2)},
      {List.of(HELO, "<TAIKYOKU oya=\"0\"/>"), Duration.ofMinutes(2)}
    };
  }

  @Test(dataProvider = "silentPeers", timeOut = 5_000)
  public void loginAndGameReadsHaveDeadlines(List<String> messages, Duration expected) {
    try (SilentTransport transport = new SilentTransport(messages)) {
      Assert.assertThrows(
          SocketTimeoutException.class,
          () ->
              TenhouClient.play(
                  transport, Variant.TENHOU_4P, "C1", "Epsilon", (view, slots, slot) -> 0));
      Assert.assertEquals(transport.timeout, expected);
    }
  }

  @DataProvider
  public Object[][] waitingForTable() {
    return new Object[][] {{List.of(HELO)}, {List.of(HELO, GO, "<REJOIN t=\"C1,9,r\"/>")}};
  }

  /** 入室待ちは受信の期限を設けず、定期送信が失敗したときに接続を閉じて受信を起こす。 */
  @Test(dataProvider = "waitingForTable", timeOut = 5_000)
  public void aFailedKeepAliveWakesTheWaitForATable(List<String> messages) {
    var timing =
        new TenhouClient.Timing(
            Duration.ofMillis(10), Duration.ofMillis(10), Duration.ofMillis(20));
    try (SilentTransport transport = new SilentTransport(messages)) {
      Assert.assertThrows(
          IOException.class,
          () ->
              TenhouClient.play(
                  transport, Variant.TENHOU_4P, "C1", "Epsilon", (view, slots, slot) -> 0, timing));
      Assert.assertNull(transport.timeout);
      Assert.assertEquals(transport.keepAlives, 3);
      Assert.assertEquals(transport.closed.getCount(), 0L);
    }
  }

  /** メッセージが尽きた後、期限付きの受信は時間切れにし、期限なしなら実際に切断まで待つ。 */
  private static final class SilentTransport implements Transport.Timed {

    private final ArrayDeque<String> messages;
    private final CountDownLatch closed = new CountDownLatch(1);
    private Duration timeout;
    private int keepAlives;

    SilentTransport(List<String> messages) {
      this.messages = new ArrayDeque<>(messages);
    }

    @Override
    public Frame read(Duration timeout) throws IOException, InterruptedException {
      if (messages.isEmpty()) {
        this.timeout = timeout;
        throw new SocketTimeoutException();
      }
      return read();
    }

    @Override
    public Frame read() throws IOException, InterruptedException {
      if (messages.isEmpty()) {
        closed.await();
        throw new IOException("Connection closed");
      }
      return new Frame(messages.removeFirst(), System.nanoTime());
    }

    @Override
    public void send(String text) throws IOException {
      if (text.equals("<Z/>") && ++keepAlives == 3) {
        throw new IOException("Keepalive failed");
      }
    }

    @Override
    public void close() {
      closed.countDown();
    }
  }

  @DataProvider
  public Object[][] tables() {
    return new Object[][] {{Variant.TENHOU_4P, 1, "9"}, {Variant.TENHOU_3P, 2, "25"}};
  }

  /** ログインして、卓のルールに合う種別で個室に申し込む。自己対局の半荘の全てのメッセージに返すはずのメッセージを送り、終局で戻る。 */
  @Test(dataProvider = "tables")
  public void aRecordedGameIsPlayedAfterTheLogin(Variant variant, int seed, String type)
      throws IOException, InterruptedException {
    String id = "self-" + seed;
    String xml = TenhouXml.write(RecordedGames.play(variant, seed, id));
    LiveTranscript transcript = LiveTranscript.of(variant, xml, id, 2, true);
    List<String> frames = new ArrayList<>();
    frames.add(HELO);
    List<String> expected = new ArrayList<>();
    expected.add(
        "{\"tag\":\"HELO\",\"name\":\"Epsilon+%E3%83%86%E3%82%B9%E3%83%88\",\"sx\":\"M\"}");
    expected.add("{\"tag\":\"LOBBY\",\"id\":\"C12345678\"}");
    expected.add("{\"tag\":\"JOIN\",\"t\":\"C12345678," + type + "\"}");
    for (LiveTranscript.Line line : transcript.lines()) {
      frames.add(line.message());
      expected.addAll(line.replies());
    }
    ArrayDeque<LiveTranscript.Decision> decisions = new ArrayDeque<>(transcript.decisions());
    FakeTransport transport = new FakeTransport(frames);
    int mismatches =
        TenhouClient.play(
            transport,
            variant,
            "C12345678",
            "Epsilon テスト",
            (view, slots, slot) -> {
              LiveTranscript.Decision decision = decisions.removeFirst();
              return decision.legal().indexOf(decision.code());
            });
    Assert.assertEquals(mismatches, 0);
    Assert.assertEquals(transport.sent(), expected);
    Assert.assertTrue(decisions.isEmpty());
  }

  @Test
  public void aLoginAnsweredWithAnotherTagFails() {
    FakeTransport transport = new FakeTransport(List.of("<LN/>"));
    Assert.assertThrows(
        IOException.class,
        () ->
            TenhouClient.play(
                transport,
                Variant.TENHOU_4P,
                "C1",
                "Epsilon",
                (view, slots, slot) -> {
                  throw new AssertionError("No decision before the login");
                }));
  }

  /** 終局の前に接続が切れたら IOException を投げる。 */
  @Test
  public void aConnectionLostMidGameFails() {
    FakeTransport transport = new FakeTransport(List.of(HELO, GO));
    Assert.assertThrows(
        IOException.class,
        () ->
            TenhouClient.play(
                transport,
                Variant.TENHOU_4P,
                "C1",
                "Epsilon",
                (view, slots, slot) -> {
                  throw new AssertionError("No decision without a round");
                }));
    Assert.assertEquals(transport.sent().get(transport.sent().size() - 1), LiveTranscript.GOK);
  }
}
