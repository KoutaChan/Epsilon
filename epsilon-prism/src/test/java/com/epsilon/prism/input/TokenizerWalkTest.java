package com.epsilon.prism.input;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import static org.testng.Assert.assertTrue;

import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.prism.TableWalk;
import com.sun.management.ThreadMXBean;
import java.lang.management.ManagementFactory;
import java.util.Arrays;
import java.util.Locale;
import java.util.function.Consumer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.testng.annotations.Test;

/** 実戦の判断を全履歴で符号化し、行の妥当性とライターの割り当て量を確かめる。 */
public class TokenizerWalkTest {
  private static final Logger log = LoggerFactory.getLogger(TokenizerWalkTest.class);

  private static final int SMALL_GAMES = 8;
  private static final int LARGE_GAMES = 100;

  /** 確保の数え方そのものの揺れを許す幅（バイト）。測る判断は 10^5 以上なので、1 判断に 1 つでも確保すれば MB に届く。 */
  private static final long SLACK_BYTES = 4_096;

  @Test(dataProvider = "formats", dataProviderClass = InputFormatTest.class, timeOut = 600_000)
  public void everyDecisionPassesTheWriterChecks(InputFormat format) {
    Walk walk = new Walk(format, o -> {});
    play(walk, SMALL_GAMES);
    log.info(walk.summary());
    assertTrue(walk.decisions >= 3_000, "decisions " + walk.decisions);
    if (format.variant() == TENHOU_3P) assertTrue(walk.nukis > 0, walk.summary());
    assertTrue(walk.kinds[EngineDecisionKind.TURN.ordinal()] > 0, walk.summary());
    assertTrue(walk.kinds[EngineDecisionKind.RESPONSE.ordinal()] > 0, walk.summary());
    assertTrue(walk.kinds[EngineDecisionKind.POST_CALL_DAHAI.ordinal()] > 0, walk.summary());
    assertTrue(walk.calls > 0 && walk.wins > 0, walk.summary());
  }

  @Test(
      dataProvider = "formats",
      dataProviderClass = InputFormatTest.class,
      groups = "slow",
      timeOut = 1_800_000)
  public void everyDecisionPassesTheWriterChecksWithoutAllocating(InputFormat format) {
    checkAllocations(format, o -> {});
  }

  public static void checkAllocations(InputFormat format, Consumer<Observation> extra) {
    // 同じ半荘を同じヘルパーで 2 回通し、2 回目を測る。初めて通るコードでの 1 回だけの確保（作業領域の伸び、enum の switch の表のクラスの初期化など）は 1 回目に済む。
    Walk walk = new Walk(format, extra);
    int games = format.variant() == TENHOU_3P ? LARGE_GAMES : 50;
    play(walk, games);
    walk.startMeasuring();
    play(walk, games);
    log.info(walk.summary());
    assertTrue(walk.decisions >= 100_000, "decisions " + walk.decisions);
    assertTrue(
        walk.calls > 0
            && walk.kans > 0
            && walk.wins > 0
            && (format.variant() != TENHOU_3P || walk.nukis > 0),
        walk.summary());
    assertTrue(
        walk.maxEvents > (format.variant() == TENHOU_3P ? 60 : 100),
        "longest public record " + walk.maxEvents);
    if (format.variant() != TENHOU_3P) {
      for (var kind : EngineDecisionKind.values()) {
        if (kind.in(format.variant()))
          assertTrue(walk.kinds[kind.ordinal()] > 0, "no " + kind + " decision");
      }
    }
    assertTrue(walk.allocated < SLACK_BYTES, "allocated bytes " + walk.summary());
  }

  private static void play(Walk walk, int games) {
    for (TableWalk.Policy policy : TableWalk.Policy.values()) {
      new TableWalk(walk.encoder.format.variant(), policy)
          .run(
              (walk.encoder.format.variant() == TENHOU_3P ? 7_100 : 7_000) + policy.ordinal(),
              games,
              walk);
    }
  }

  private static final class Walk implements TableWalk.Visitor {
    private final RowEncoder encoder;
    private final Consumer<Observation> extra;

    Walk(InputFormat format, Consumer<Observation> extra) {
      encoder = new RowEncoder(format);
      this.extra = extra;
    }

    private final ThreadMXBean threads = (ThreadMXBean) ManagementFactory.getThreadMXBean();
    private final long[] kinds = new long[EngineDecisionKind.values().length];
    private boolean measure;
    private long decisions;
    private long calls;
    private long kans;
    private long wins;
    private long nukis;
    private int maxEvents;
    private long allocated;

    void startMeasuring() {
      measure = true;
      decisions = 0;
      calls = 0;
      kans = 0;
      wins = 0;
      nukis = 0;
      maxEvents = 0;
      Arrays.fill(kinds, 0L);
    }

    @Override
    public void decision(Engine engine, int slot) {
      long before = measure ? threads.getCurrentThreadAllocatedBytes() : 0L;
      Observation o = encoder.encode(engine, slot);
      extra.accept(o);
      if (measure) {
        allocated += threads.getCurrentThreadAllocatedBytes() - before;
      }
      decisions++;
      kinds[o.decisionKind().ordinal()]++;
      maxEvents = Math.max(maxEvents, o.publicEvents());
      for (int action = 0; action < o.legalActions(); action++) {
        switch (o.action(action).type()) {
          case CHI, PON -> calls++;
          case DAIMINKAN, ANKAN, KAKAN -> kans++;
          case TSUMO_AGARI, RON_AGARI -> wins++;
          case NUKI -> nukis++;
          default -> {}
        }
      }
    }

    String summary() {
      return String.format(
          Locale.ROOT,
          "TOKENIZER walk: decisions %d kinds %s calls %d kans %d wins %d nukis %d maxPublicEvents"
              + " %d allocated %d B",
          decisions,
          Arrays.toString(kinds),
          calls,
          kans,
          wins,
          nukis,
          maxEvents,
          allocated);
    }
  }
}
