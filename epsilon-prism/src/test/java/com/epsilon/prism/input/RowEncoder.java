package com.epsilon.prism.input;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.agent.observe.ObservationWriter;
import com.epsilon.agent.observe.codec.Bfloat16;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.prism.input.FieldSpec.BoundedField;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputSchema.DiscardExact;
import com.epsilon.prism.input.InputSchema.EventField;
import com.epsilon.prism.input.InputSchema.RoundField;
import com.epsilon.prism.input.InputSchema.SeatField;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.InputSchema.TransitionField;
import com.epsilon.prism.input.InputSchema.TransitionScalar;
import com.epsilon.prism.input.InputSchema.WinExact;

/** 判断を 1 行のバッチに書き、入力の列を読み出す。次の判断で同じ領域を使い回す。 */
final class RowEncoder {

  final InputFormat format;
  private final ObservationWriter writer;
  private final ObservationBatch observations;
  private final Observation read;
  final Tokenizer tokenizer;
  final HostBatch batch;

  RowEncoder(InputFormat format) {
    this.format = format;
    var variant = format.variant();
    writer = new ObservationWriter(variant);
    observations = new ObservationBatch(variant, 1 << 12);
    read = new Observation(variant);
    tokenizer = new Tokenizer(format);
    batch = InputSamples.allocate(format, 1);
  }

  /** 判断する席の観測を返す。次の取り込みで同じ領域を使い回す。 */
  Observation capture(Engine engine, int slot) {
    Decisions decisions = engine.decisions();
    observations.clear();
    int index = writer.capture(engine.view(decisions.seat(slot)), decisions, slot, observations);
    return read.bind(observations, index);
  }

  /** 判断する席の観測を取り込み、1 行のバッチに書く。 */
  Observation encode(Engine engine, int slot) {
    return encode(capture(engine, slot));
  }

  Observation encode(Observation observation) {
    BatchPlan plan = batch.plan();
    plan.clear();
    if (plan.add(observation) != 0) {
      throw new IllegalStateException("one observation does not fit a one-row batch");
    }
    plan.seal();
    tokenizer.write(observation, batch, 0);
    return observation;
  }

  Observation at(PlayedScene scene, int seat) {
    return encode(scene.engine, scene.engine.decisions().slotOf(seat));
  }

  static int action(Observation o, Action.Type type, int tile) {
    for (int index = 0; index < o.legalActions(); index++) {
      Action action = o.action(index);
      if (action.type() == type && (tile < 0 || action.tile() == tile)) {
        return index;
      }
    }
    throw new AssertionError("no " + type + " of tile " + tile);
  }

  static int action(Observation o, Action.Type type) {
    return action(o, type, -1);
  }

  /** テンソルの要素 1 つ分のバイトを返す。 */
  byte[] bytes(Tensor tensor, int element) {
    int width = format.width(tensor) * tensor.element().bytes();
    byte[] out = new byte[width];
    batch.blob().get(batch.plan().offset(tensor) + element * width, out);
    return out;
  }

  /** 手ごとの列の値。 */
  int column(int action, ActionColumn column) {
    int at =
        batch.plan().offset(Tensor.ACTION_COLUMN)
            + (action * format.width(Tensor.ACTION_COLUMN) + column.ordinal()) * Integer.BYTES;
    return batch.blob().getInt(at);
  }

  private int category(Tensor tensor, int element, int column) {
    int at = batch.plan().offset(tensor) + element * format.width(tensor) + column;
    return batch.blob().get(at) & 0xFF;
  }

  /** 局のトークンのフィールドの値。 */
  int round(RoundField field) {
    return category(Tensor.ROUND_CATEGORY, 0, format.round().column(field));
  }

  /** 席のトークンのフィールドの値。 */
  int seat(int relativeSeat, SeatField field) {
    return category(Tensor.SEAT_CATEGORY, relativeSeat, format.seat().column(field));
  }

  /** 牌のトークンのフィールドの値（繰り返さないフィールド）。 */
  int tile(int token, TileField field) {
    return category(Tensor.TILE_CATEGORY, token, format.tile().column(field));
  }

  /** 牌のトークンのフィールドの値（繰り返すフィールド）。 */
  int tile(int token, TileField field, int repeat) {
    return category(Tensor.TILE_CATEGORY, token, format.tile().column(field, repeat));
  }

  /** イベントのトークンのフィールドの値。 */
  int event(int position, EventField field) {
    return category(Tensor.EVENT_CATEGORY, position, format.event().column(field));
  }

  /** 遷移のフィールドの値。 */
  int transition(int transition, TransitionField field) {
    return category(Tensor.TRANSITION_CATEGORY, transition, format.transition().column(field));
  }

  /** 遷移の数値のフィールドの値（正規化の後）。 */
  float transitionScalar(int transition, TransitionScalar field) {
    int at =
        batch.plan().offset(Tensor.TRANSITION_SCALAR)
            + (transition * format.width(Tensor.TRANSITION_SCALAR) + field.ordinal()) * Short.BYTES;
    return Bfloat16.toFloat(batch.blob().getShort(at));
  }

  /** B に直接渡す遷移ごとの値（正規化の後）。 */
  float discardExact(int transition, DiscardExact field) {
    int at =
        batch.plan().offset(Tensor.DISCARD_EXACT)
            + (transition * format.width(Tensor.DISCARD_EXACT) + field.ordinal()) * Float.BYTES;
    return batch.blob().getFloat(at);
  }

  /** ロンとツモのゲートに直接渡す手ごとの値（正規化の後）。 */
  float winExact(int action, WinExact field) {
    int at =
        batch.plan().offset(Tensor.ACTION_EXACT)
            + (action * format.width(Tensor.ACTION_EXACT) + format.winFields().index(field))
                * Float.BYTES;
    return batch.blob().getFloat(at);
  }

  /** enum のフィールドに書かれる値（語彙の中の位置 + 1）。 */
  int id(BoundedField field, Enum<?> value) {
    return Ids.of(field.spec(format.variant()).values(), value);
  }
}
