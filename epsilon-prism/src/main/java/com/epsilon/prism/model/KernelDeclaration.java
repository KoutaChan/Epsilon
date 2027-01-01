package com.epsilon.prism.model;

import com.epsilon.agent.facts.MahjongTileRelation;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.prism.input.BatchPlan;
import com.epsilon.prism.input.CandidateCodes.Slot;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Axis;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.input.InputSchema.RelationAttribute;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.InputSchema.TransitionField;
import java.util.stream.IntStream;

/** カーネルに渡す、入力の並びとモデルの形の宣言。値の順は、カーネルが読む順と同じ。 */
public final class KernelDeclaration {

  /** カーネルが計算できるネットワークの幅。 */
  private static final int HIDDEN = 256;

  /** カーネルが計算できる、V4 の河の段の幅。 */
  public static final int RIVER = 48;

  /** モデルの形の種類。順は、カーネルの番号と同じ。 */
  private enum Kind {
    COMPOSED,
    TRANSITION
  }

  private final InputFormat format;
  private final IntStream.Builder values = IntStream.builder();

  private KernelDeclaration(InputFormat format) {
    this.format = format;
  }

  /**
   * モデルを宣言する。
   *
   * @param capacity 1 回に計算する個数の上限
   * @throws IllegalArgumentException カーネルが計算できない形のとき
   */
  public static int[] of(ModelHeader header, BatchPlan.Capacity capacity) {
    requireSupported(header);
    PrismShape shape = header.shape();
    var declaration = new KernelDeclaration(header.format());
    switch (shape) {
      case PrismShape.Composed composed -> declaration.composed(composed);
      case PrismShape.V4 v4 -> declaration.transition(v4);
    }
    declaration.add(
        capacity.rows(),
        capacity.events(),
        capacity.transitions(),
        capacity.actions(),
        BatchPlan.maxBytes(header.format(), capacity));
    return declaration.values.build().toArray();
  }

  /** デバイスを開く前に、ルールと形の組み合わせに専用カーネルがあることを確かめる。 */
  public static void requireSupported(ModelHeader header) {
    Variant variant = header.format().variant();
    if (header.shape().hidden() != HIDDEN) throw unsupported(header, "hidden=" + HIDDEN);
    switch (header.shape()) {
      case PrismShape.V2 v2 -> {
        if (variant != Variant.TENHOU_4P || v2.depth() != 2) {
          throw unsupported(header, "TENHOU_4P with depth=2");
        }
      }
      case PrismShape.V3 v3 -> {
        if (variant != Variant.TENHOU_3P) throw unsupported(header, "TENHOU_3P");
      }
      case PrismShape.V4 v4 -> {
        if (v4.river() != RIVER) throw unsupported(header, "river=" + RIVER);
      }
    }
  }

  private static IllegalArgumentException unsupported(ModelHeader header, String required) {
    return new IllegalArgumentException(
        "No NATIVE kernels for "
            + header.shape()
            + " on "
            + header.format().variant()
            + " (requires "
            + required
            + "); use EAGER kernels");
  }

  /** 1 回分の入力の、個数と領域の始まり。 */
  public static int[] counts(BatchPlan plan) {
    var counts = IntStream.builder();
    for (Axis axis : new Axis[] {Axis.ROW, Axis.EVENT, Axis.TRANSITION, Axis.ACTION}) {
      counts.add(plan.count(axis));
    }
    counts.add(plan.bytes());
    for (Tensor tensor : Tensor.values()) counts.add(plan.offset(tensor));
    return counts.build().toArray();
  }

  private void add(int... added) {
    for (int value : added) values.add(value);
  }

  private void addFloat(double value) {
    values.add(Float.floatToRawIntBits((float) value));
  }

  private void composed(PrismShape.Composed shape) {
    add(Kind.COMPOSED.ordinal());
    input();
    embeddings();
    add(format.keys().codes());
    switch (shape) {
      case PrismShape.V2 v2 -> add(0, v2.ffn());
      case PrismShape.V3 v3 -> add(1, v3.ffn(), v3.context(), v3.tile());
    }
    add(shape.candidate(), shape.gate(), MahjongTileRelation.values().length);
    add(format.roles().size());
    for (ActionRole role : format.roles()) {
      add(role.composition().ordinal(), role.gate() ? GateValue.kind(format, role) : -1);
    }
    add((int) format.roles().stream().filter(ActionRole::gate).count());
    addFloat(shape.epsilon());
    addFloat(GateValue.TEMPERATURE);
  }

  private void transition(PrismShape.V4 shape) {
    add(Kind.TRANSITION.ordinal());
    input();
    add(shape.networks());
    for (TileField field : BoardFacts.FIELDS) add(format.tile().column(field, 0));
    embeddings();
    add(format.keys().codes());
    add(format.candidateCodes().slots().size());
    for (Slot slot : format.candidateCodes().slots()) add(slot.rows());
    add(shape.depth(), shape.ffn(), shape.candidate(), shape.product());
    addFloat(shape.epsilon());
    addFloat(TransitionNetwork.TEMPERATURE);
  }

  /** 入力の領域の幅と、カーネルが値を読む列。 */
  private void input() {
    add(format.seats(), format.tiles());
    for (Tensor tensor : Tensor.values()) add(format.width(tensor));
    for (RowColumn column :
        new RowColumn[] {
          RowColumn.FIRST_EVENT,
          RowColumn.EVENTS,
          RowColumn.FIRST_ACTION,
          RowColumn.ACTIONS,
          RowColumn.FIRST_TRANSITION,
          RowColumn.TRANSITIONS
        }) {
      add(column.ordinal());
    }
    for (ActionColumn column : ActionColumn.values()) add(column.ordinal());
    for (RelationAttribute attribute :
        new RelationAttribute[] {
          RelationAttribute.TILE,
          RelationAttribute.OWNER,
          RelationAttribute.EVENT,
          RelationAttribute.OWNER_RIICHI_EVENT,
          RelationAttribute.OWNER_LAST_DISCARD_EVENT,
          RelationAttribute.LINK,
          RelationAttribute.SAFETY
        }) {
      add(format.relation().column(attribute, 0));
    }
    add(format.transition().column(TransitionField.CALL_DISCARD));
    add(format.transition().column(TransitionField.MAIN_TILE));
  }

  private void embeddings() {
    for (TokenType type : TokenType.values()) EmbeddingTables.of(format, type).declare(values);
    EmbeddingTables.ofTransitions(format).declare(values);
  }
}
