package com.epsilon.prism.train.learn;

import com.epsilon.prism.Limits;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.input.InputSchema.RelationAttribute;
import com.epsilon.prism.input.InputSchema.TransitionField;
import com.epsilon.prism.model.BoardFacts;
import com.epsilon.prism.model.FieldPack;
import com.epsilon.prism.model.PrismShape;
import com.epsilon.prism.model.RelationCodes;
import com.epsilon.prism.model.RiverReader;
import com.epsilon.prism.model.TokenType;
import com.epsilon.prism.model.TransitionNetwork;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;

/** 1 本の学習で使う形。列は native の構造体のフィールド順に書く。 */
final class KernelShapes {
  private static final int TOKEN_FIELDS = 24;
  private static final int TRANSITION_FIELDS = 20;
  private static final int ROW_WIDTH = RowColumn.values().length;

  /** 1 トークンの関係の属性。安全度だけは相手ごとに 1 列ある。 */
  private record Relations(
      int width,
      int tile,
      int owner,
      int event,
      int riichi,
      int lastDiscard,
      int link,
      int safety,
      int opponents) {
    static Relations of(InputFormat format) {
      var relation = format.relation();
      return new Relations(
          relation.width(),
          relation.column(RelationAttribute.TILE, 0),
          relation.column(RelationAttribute.OWNER, 0),
          relation.column(RelationAttribute.EVENT, 0),
          relation.column(RelationAttribute.OWNER_RIICHI_EVENT, 0),
          relation.column(RelationAttribute.OWNER_LAST_DISCARD_EVENT, 0),
          relation.column(RelationAttribute.LINK, 0),
          relation.column(RelationAttribute.SAFETY, 0),
          relation.spec(RelationAttribute.SAFETY).repeats());
    }

    void write(IntBuffer out) {
      out.put(width).put(tile).put(owner).put(event).put(riichi).put(lastDiscard);
      out.put(link).put(safety).put(opponents);
    }
  }

  /** 幹と候補の層が、行の数の端に足す余り。 */
  private static final int PADDING = 48;

  /** どの局面がそろっても、カーネルが配列の番号を 32 ビットで数えられる、1 度に逆伝播する比較の数の上限。 */
  static int maxRows(PrismShape.V4 shape, InputFormat format) {
    // 同じ中身のイベントをまとめると、最も多くて、イベントの半分の行が増える。
    int tokens = format.fixedTokens() + format.maxEvents() + format.maxEvents() / 2;
    int trunk = Integer.MAX_VALUE / Math.max(shape.hidden(), shape.ffn()) - PADDING;
    int layer = Integer.MAX_VALUE / Math.max(shape.hidden(), shape.candidate()) - PADDING;
    int product = Integer.MAX_VALUE / 2 / shape.product() - PADDING;
    return Math.min(trunk / tokens, Math.min(layer, product) / Limits.MAX_TRANSITIONS);
  }

  private final int[] trunk;
  private final int[] transitions;
  private final int[] heads;
  private final float[] coefficients;
  final int riverRow;
  final float epsilon;

  KernelShapes(PrismShape.V4 shape, InputFormat format, BoardSets sets) {
    trunk = trunk(shape, format, sets.members().length);
    transitions = transitions(shape, format);
    heads = heads(format);
    coefficients = TrainingModel.coefficients(format.seats());
    // 河の盤は末尾に 8 要素の余りを置き、行の幅を 16 要素にそろえる。
    riverRow = Math.ceilDiv((format.seats() - 1) * RiverReader.CELL + 8, 16) * 16;
    epsilon = (float) shape.epsilon();
  }

  private static int[] trunk(PrismShape.V4 shape, InputFormat format, int sets) {
    var d = IntBuffer.allocate(452);
    d.put(0).put(format.fixedTokens()).position(6);
    d.put(shape.depth()).put(shape.heads()).put(shape.ffn()).put(0);
    d.put(RelationCodes.SEGMENTS).put(RelationCodes.ENTRIES);
    d.put(ROW_WIDTH).put(RowColumn.FIRST_EVENT.ordinal()).put(RowColumn.EVENTS.ordinal());
    d.put(sets).put(BoardFacts.count(format.variant()));
    d.put(format.width(Tensor.TILE_CATEGORY));
    for (var field : BoardFacts.FIELDS) d.put(format.tile().column(field, 0));
    d.put(format.seats()).put(BoardFacts.meldBits(format.variant()));
    Relations.of(format).write(d);
    for (var type : TokenType.values()) {
      var fields = type.pack(format);
      d.put(type.perRow(format)).put(type.first(format));
      d.put(format.width(type.category()));
      d.put(type.scalar() == null ? 0 : format.width(type.scalar()));
      d.put(type.dimension()).put(fields.tableRows());
      d.put(fields.embeddedColumns().length).put(fields.flagColumns().length);
      fields.write(d, TOKEN_FIELDS);
      FieldPack.write(d, fields.flagUnits(), TOKEN_FIELDS);
    }
    d.put(shape.river());
    assert !d.hasRemaining();
    return d.array();
  }

  private static int[] transitions(PrismShape.V4 shape, InputFormat format) {
    var fields = FieldPack.of(format).transition();
    var segments = format.candidateCodes();
    var d = IntBuffer.allocate(101);
    d.position(2);
    d.put(format.fixedTokens()).put(format.tiles());
    d.put(shape.heads()).put(shape.candidate()).put(format.keys().codes());
    d.put(ROW_WIDTH).put(RowColumn.FIRST_TRANSITION.ordinal()).put(RowColumn.TRANSITIONS.ordinal());
    d.put(format.width(Tensor.TRANSITION_CATEGORY));
    d.put(format.width(Tensor.TRANSITION_SCALAR)).put(format.width(Tensor.DISCARD_EXACT));
    d.put(format.transition().column(TransitionField.MAIN_TILE));
    d.put(format.transition().column(TransitionField.CALL_DISCARD));
    d.put(fields.tableRows());
    d.put(fields.embeddedColumns().length).put(fields.flagColumns().length);
    fields.write(d, TRANSITION_FIELDS);
    d.put(segments.codeWidth()).put(segments.tableRows()).put(segments.slots().size());
    for (var slot : segments.slots()) d.put(slot.column()).put(slot.firstRow()).put(slot.rows());
    // SegmentLayout は区分 6 個までの領域を取る。
    d.position(99);
    d.put(shape.product()).put(shape.river());
    return d.array();
  }

  private static int[] heads(InputFormat format) {
    var d = IntBuffer.allocate(14);
    d.put(3, format.fixedTokens());
    d.position(8);
    d.put((int) format.roles().stream().filter(ActionRole::gate).count());
    d.put(format.width(Tensor.DISCARD_EXACT)).put(format.width(Tensor.ACTION_EXACT));
    return d.array();
  }

  int[] trunk(TrainingInputs.Batch batch) {
    var d = IntBuffer.wrap(trunk.clone());
    d.put(batch.input().rows()).position(2);
    d.put(batch.input().events()).put(batch.events().count()).put(batch.events().repeated());
    d.put(batch.index().longest());
    return d.array();
  }

  int[] transitions(HeadIndex index) {
    return IntBuffer.wrap(transitions.clone()).put(index.transitions).put(index.rows).array();
  }

  int[] heads(HeadIndex index) {
    var d = IntBuffer.wrap(heads.clone());
    d.put(index.rows).put(index.transitions).put(index.actions).position(4);
    d.put(index.discards).put(index.gates).put(index.compared).put(index.moved);
    d.position(11);
    return d.put(index.classes).array();
  }

  float[] objective(ObjectiveSettings settings, double finish, boolean cooling) {
    var d = FloatBuffer.allocate(6 + coefficients.length);
    d.put((float) settings.temperature())
        .put((float) settings.center())
        .put((float) settings.ranks());
    d.put((float) finish).put((float) (cooling ? settings.finishFade() : settings.finishFlow()));
    return d.put(TransitionNetwork.TEMPERATURE).put(coefficients).array();
  }
}
