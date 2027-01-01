package com.epsilon.prism.input;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationSchema.EventKind;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.engine.RandomGames;
import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.prism.TableWalk;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.EnumSet;
import java.util.HexFormat;
import java.util.List;
import org.testng.Assert;

/** 同じ半荘の異なる時点から複数の判断を取り、入力の各領域に行を詰める。 */
final class InputSamples {
  private static final int BATCH_ROWS = 12;

  private InputSamples() {}

  static HostBatch allocate(InputFormat format, int rows) {
    var capacity = BatchPlan.Capacity.of(format, rows);
    return new HostBatch(
        format, capacity, ByteBuffer.allocate(BatchPlan.maxBytes(format, capacity)));
  }

  static HostBatch encode(InputFormat format) {
    HostBatch batch = allocate(format, BATCH_ROWS);
    write(batch, new Tokenizer(format), sample(format, BATCH_ROWS), 0);
    return batch;
  }

  private static void write(
      HostBatch batch, Tokenizer writer, ObservationBatch records, int start) {
    var plan = batch.plan();
    var o = new Observation(plan.format().variant());
    int count = Math.min(records.size() - start, plan.capacity().rows());
    plan.clear();
    for (int row = 0; row < count; row++) {
      Assert.assertEquals(plan.add(o.bind(records, start + row)), row);
    }
    plan.seal();
    for (int row = 0; row < count; row++) writer.write(o.bind(records, start + row), batch, row);
  }

  static void assertBaseBytes(InputFormat format, String expected) throws NoSuchAlgorithmException {
    var batch = encode(format);
    var digest = MessageDigest.getInstance("SHA-256");
    digest.update(batch.blob().slice(0, batch.plan().bytes()));
    Assert.assertEquals(HexFormat.of().formatHex(digest.digest()), expected);
  }

  /** 行の並び、バッチの区切り、各領域の間の余白も含めて配布時の入力と照合する。 */
  static void assertHistory(InputFormat format) throws Exception {
    var rows = history(format.variant());
    var batch = allocate(format, BATCH_ROWS);
    var writer = new Tokenizer(format);
    var digest = MessageDigest.getInstance("SHA-256");
    for (int start = 0; start < rows.size(); start += BATCH_ROWS) {
      write(batch, writer, rows, start);
      digest.update(batch.blob().slice(0, batch.plan().bytes()));
    }
    String name = format.variant() + "-input.txt";
    try (var stream = InputSamples.class.getResourceAsStream(name)) {
      Assert.assertNotNull(stream, name);
      var expected = new String(stream.readAllBytes(), StandardCharsets.UTF_8).lines().toList();
      Assert.assertEquals(
          List.of(
              format.description(),
              "rows=" + rows.size(),
              "sha256=" + HexFormat.of().formatHex(digest.digest())),
          expected);
    }
  }

  /** 長い河・副露・立直・槓・抜き北を含む、公開された全ての種類の判断を集める。 */
  private static ObservationBatch history(Variant variant) {
    var rows = new ObservationBatch(variant, 4096);
    var single = new ObservationBatch(variant, 256);
    var capture = new ObservationWriter(variant);
    var o = new Observation(variant);
    var kinds = EnumSet.noneOf(EngineDecisionKind.class);
    int[] seen = {0};
    for (var policy : List.of(TableWalk.Policy.CALLS, TableWalk.Policy.GREEDY)) {
      new TableWalk(variant, policy)
          .run(
              7000 + policy.ordinal(),
              50,
              (engine, slot) -> {
                var decisions = engine.decisions();
                var kind = decisions.kind(slot);
                if (++seen[0] % 113 != 0 && kinds.contains(kind)) return;
                kinds.add(kind);
                single.clear();
                capture.capture(engine.view(decisions.seat(slot)), decisions, slot, single);
                rows.add(o.bind(single, 0));
              });
    }
    if (variant.has(RuleFlag.NUKI)) {
      Observation scene = PlayedScene.nukiResponse().observation(1);
      rows.add(scene);
      kinds.add(scene.decisionKind());
    }
    for (var kind : EngineDecisionKind.values()) {
      if (kind.in(variant)) Assert.assertTrue(kinds.contains(kind), variant + " missing " + kind);
    }
    boolean longRiver = false, riichi = false, kan = false, nuki = false;
    for (int i = 0; i < rows.size(); i++) {
      o.bind(rows, i);
      int[] discards = new int[variant.seats()];
      for (int e = 0; e < o.events(); e++) {
        if (o.eventKind(e) == EventKind.DISCARD) longRiver |= ++discards[o.eventAuthor(e)] >= 16;
      }
      for (int seat = 0; seat < variant.seats(); seat++) {
        riichi |= o.riichi(seat) != RiichiState.NONE;
        nuki |= o.nuki(seat) > 0;
      }
      kan |= o.kanDoraIndicators() > 0;
    }
    Assert.assertTrue(longRiver && riichi && kan && (!variant.has(RuleFlag.NUKI) || nuki));
    return rows;
  }

  static ObservationBatch sample(InputFormat format, int rows) {
    var variant = format.variant();
    var game = RandomGames.start(variant, 721);
    var records = new ObservationBatch(variant, 4096);
    var capture = new ObservationWriter(variant);
    for (int step = 0; records.size() < rows; step++, game.step()) {
      if (game.boundary() != Boundary.DECISIONS || step % 5 != 0) continue;
      var decisions = game.engine.decisions();
      capture.capture(game.engine.view(decisions.seat(0)), decisions, 0, records);
    }
    return records;
  }
}
