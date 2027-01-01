package com.epsilon.prism.train.learn;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertNotSame;
import static org.testng.Assert.assertSame;
import static org.testng.Assert.assertTrue;
import static org.testng.Assert.expectThrows;

import ai.djl.ndarray.NDManager;
import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.runtime.PinnedUploads;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.base.torch.Torch;
import com.epsilon.mahjong.action.Action.Type;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.model.NetworkInputs;
import com.epsilon.prism.model.SmallModel;
import com.epsilon.prism.model.Staging;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.List;
import org.testng.annotations.Test;

public class TrainingInputsTest {
  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void eachComparedActionNeedsItsOwnRankDistribution(Variant rule) {
    var header = new SmallModel(rule, SmallModel.published(1)).header();
    var rows = Examples.rows(rule).subList(0, 1);
    var ranks = rows.getFirst().ranks();
    int seats = rule.seats();
    try (var cpu = Torch.cpu();
        var source =
            new TrainingInputs(
                cpu, header.format(), Examples.update(1, 1, 1), header.reward().utilities())) {
      // 先頭の手は順位が確定し、次の手は 1 位から最下位まで確率が等しい。
      Arrays.fill(ranks, seats, ranks.length, 1f / seats);
      var step = source.encode(rows, new boolean[1], new float[] {1}, 0);
      var batch = source.send(cpu, step).getFirst();
      assertEquals(batch.index().targets().getLast().toFloatArray(), ranks);

      for (float[] invalid :
          new float[][] {
            {0, 0, 0}, {.9f, 0, 0}, {-.1f, .5f, .6f}, {Math.nextUp(1f), 0, 0}, {Float.NaN, 0, 0}
          }) {
        Arrays.fill(ranks, seats, ranks.length, 0);
        System.arraycopy(invalid, 0, ranks, seats, invalid.length);
        expectThrows(
            IllegalArgumentException.class,
            () -> source.encode(rows, new boolean[1], new float[] {1}, 0));
      }

      // 2 手を合わせると 2 だが、それぞれの合計は 0.9、1.1。
      Arrays.fill(ranks, 0);
      ranks[0] = .9f;
      ranks[seats] = .6f;
      ranks[seats + 1] = .5f;
      expectThrows(
          IllegalArgumentException.class,
          () -> source.encode(rows, new boolean[1], new float[] {1}, 0));
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void onlyComparedActionsAndTheirBasesRemainWithTheSameValues(Variant rule) {
    var model = new SmallModel(rule, SmallModel.published(1));
    var header = model.header();
    var words = Examples.firstTurn(rule, 0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33, 0);
    var view = new Observation(rule).bind(words, 0);
    byte turn = -1;
    byte discard = -1;
    byte other = -1;
    int candidates = 0;
    for (byte a = 0; a < view.legalActions(); a++) {
      var type = view.action(a).type();
      if (type == Type.TSUMO_AGARI) turn = a;
      if (type == Type.DAHAI || type == Type.RIICHI_DAHAI) candidates++;
      if (type == Type.DAHAI) {
        other = discard;
        discard = a;
      }
    }
    assertTrue(turn >= 0 && other >= 0);
    var rows =
        List.of(
            Examples.compare(view, words, turn, discard),
            Examples.compare(view, words, other, discard));
    try (var owner = Torch.cpu();
        var source =
            new TrainingInputs(
                owner, header.format(), Examples.update(2, 2, 1), header.reward().utilities())) {
      var step = source.encode(rows, new boolean[2], new float[] {1, 1}, 0);
      var input = step.parts.getFirst().input();
      assertEquals(input.rows().getFirst().legal(), candidates + 1);
      assertEquals(input.rows().getLast().legal(), 2);
      var modelWeights = model.create(owner);
      var staging = new Staging();
      var full = NetworkInputs.stage(owner, input.host(), staging);
      var selected = NetworkInputs.stage(input.send(owner), input.columns(), staging);
      staging.send(owner);
      var before = modelWeights.scores(full, 0, Precision.FLOAT32).toFloatArray();
      var after = modelWeights.scores(selected, 0, Precision.FLOAT32).toFloatArray();
      for (int r = 0; r < rows.size(); r++) {
        int first = input.columns().row(r, RowColumn.FIRST_ACTION);
        for (int i = 0; i < rows.get(r).actions().length; i++) {
          int from = input.host().plan().firstAction(r) + rows.get(r).actions()[i];
          int to = first + input.rows().get(r).actions()[i];
          assertEquals(after[to], before[from], 1e-5f);
        }
      }
    }
  }

  @Test(dataProvider = "variants", dataProviderClass = SmallModel.class)
  public void headRowsKeepTargetsAndTransitionIndicesAfterSorting(Variant rule) {
    var model = new SmallModel(rule, SmallModel.published(1));
    var header = model.header();
    var utilities = header.reward().utilities();
    var rows = Examples.rows(rule).reversed();
    var fresh = new boolean[rows.size()];
    var weights = new float[rows.size()];
    for (int i = 0; i < rows.size(); i++) {
      fresh[i] = i % 2 == 0;
      weights[i] = i + 1;
    }
    try (var owner = Torch.cpu();
        var source =
            new TrainingInputs(
                owner, header.format(), Examples.update(rows.size(), 3, 1), utilities)) {
      var step = source.encode(rows, fresh, weights, .2);
      assertEquals(step.parts.size(), 3);
      var batches = source.send(owner, step);
      int events = -1;
      for (int k = 0; k < batches.size(); k++) {
        var input = step.parts.get(k).input();
        var columns = input.columns();
        var index = batches.get(k).index();
        var heads = index.tables().get(2).toIntArray();
        var moves = index.tables().get(3).toIntArray();
        var scales = index.targets().getFirst().toFloatArray();
        var expected = index.targets().get(1).toFloatArray();
        int moved = 0;
        for (int r = 0; r < index.rows; r++) {
          var row = input.rows().get(r);
          assertTrue(row.events() >= events);
          events = row.events();
          int sourceId = (int) scales[r * 2] - 1;
          assertTrue(rows.get(sourceId).observation() == row.observation());
          assertEquals(heads[r * 7 + 6], fresh[sourceId] ? 0 : 1);
          for (int i = 0; i < row.actions().length; i++) {
            assertEquals(expected[heads[r * 7 + 2] + i], (float) row.utility(i, utilities));
            int a = columns.row(r, RowColumn.FIRST_ACTION) + row.actions()[i];
            int start = columns.action(a, ActionColumn.FIRST_TRANSITION);
            for (int j = 0; j < columns.action(a, ActionColumn.TRANSITIONS); j++) {
              assertEquals(moves[moved++], start + j);
            }
          }
        }
        assertEquals(moved, index.moved);
      }
    }
  }

  @Test
  public void onlySentStepsLendTheirBuffersToLaterSteps() {
    var rule = Variant.TENHOU_3P;
    var header = new SmallModel(rule, SmallModel.published(1)).header();
    var rows = Examples.rows(rule).subList(0, 1);
    try (var cpu = Torch.cpu();
        var source =
            new TrainingInputs(
                cpu, header.format(), Examples.update(1, 1, 1), header.reward().utilities())) {
      var first = source.encode(rows, new boolean[1], new float[] {1}, .1);
      var second = source.encode(rows, new boolean[1], new float[] {1}, .1);
      var buffer = first.parts.getFirst().input();
      assertNotSame(second.parts.getFirst().input(), buffer);
      source.send(cpu, first);
      var third = source.encode(rows, new boolean[1], new float[] {1}, .1);
      assertSame(third.parts.getFirst().input(), buffer);
    }
  }

  @Test
  public void equalEventsShareAnEmbeddingButHaveSeparateGradientRows() {
    var fields = ByteBuffer.wrap(new byte[] {2, 1, 2, 2, 3, 1});
    var values = ByteBuffer.allocate(2 * fields.capacity());
    values.putShort(4, (short) 1);
    try (NDManager owner = Torch.cpu();
        var uploads = PinnedUploads.on(owner)) {
      var groups = new EventGroups(fields, values, fields.capacity());
      groups.send(uploads, owner);
      var index = groups.index();
      int[] ids = index.numbers().toIntArray();
      assertEquals(index.repeated(), 2);
      assertEquals(index.count(), 4);
      assertEquals(ids[0], ids[3]);
      assertEquals(ids[1], ids[5]);
      assertTrue(ids[0] != ids[2] && ids[0] < ids[1] && ids[1] < ids[2]);
      int[] places = index.places().toIntArray();
      int[] starts = index.starts().toIntArray();
      assertEquals(Arrays.stream(places).distinct().count(), fields.capacity());
      for (int i = 0; i < ids.length; i++) {
        int id = ids[i];
        if (id < index.repeated()) {
          assertTrue(places[i] >= starts[id] && places[i] < starts[id + 1]);
        } else {
          assertEquals(places[i], id);
        }
      }
    }
  }
}
