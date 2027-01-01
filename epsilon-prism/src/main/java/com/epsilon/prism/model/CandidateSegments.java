package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.nn.Parameter;
import com.epsilon.prism.input.CandidateCodes;
import com.epsilon.prism.input.InputFormat;
import java.util.Arrays;
import java.util.List;

/**
 * 候補の層のキーとバリューへ、牌ごとに足す差分。遷移と牌の組のコードを区分ごとに持ち、区分ごとの表の行を足す。
 *
 * <p>表の列は、前半がキー、後半がバリュー。
 */
final class CandidateSegments extends Module {

  /**
   * 遷移とトークンの組ごとの、キーとバリューの差分。
   *
   * @param table 差分の表 [表の行, 2A]（FP32）
   * @param ids 組の、表の行の番号 [遷移, トークン]（INT32）
   */
  record Offsets(NDArray table, NDArray ids) {}

  private final int fixedTokens;
  private final int firstTile;
  private final List<CandidateCodes.Slot> slots;
  private final Parameter[] tables;

  CandidateSegments(PrismShape shape, InputFormat format) {
    fixedTokens = format.fixedTokens();
    firstTile = TokenType.TILE.first(format);
    slots = format.candidateCodes().slots();
    tables = new Parameter[slots.size()];
    for (int i = 0; i < tables.length; i++) {
      var slot = slots.get(i);
      tables[i] = table(slot.parameter(), slot.rows(), 2L * shape.attention());
    }
  }

  /**
   * 区分の差分を足す。
   *
   * @param base 組のコードだけで決まる差分。番号の、局・席・牌の列の後ろに、区分ごとの牌の列が並ぶ
   * @return 組ごとに 1 行を持つ差分
   */
  Offsets add(Context context, Offsets base) {
    long transitions = base.ids().getShape().get(0);
    NDArray fixed = Context.span(base.ids(), 0, fixedTokens).reshape(-1);
    NDArray rows = NDArrays.gatherRows(base.table(), fixed).reshape(transitions, fixedTokens, -1);
    NDArray tiles = Context.span(rows, firstTile, fixedTokens);
    int width = fixedTokens - firstTile;
    for (int i = 0; i < tables.length; i++) {
      int column = slots.get(i).column();
      NDArray ids = Context.span(base.ids(), column, column + width).reshape(-1);
      NDArray sum = tiles.add(context.gather(tables[i], ids).reshape(transitions, width, -1));
      tiles.close();
      tiles = sum;
    }
    NDArray table = Context.replace(rows, firstTile, fixedTokens, tiles);
    int cells = Math.toIntExact(transitions * fixedTokens);
    return new Offsets(
        table.reshape(cells, -1),
        context.working().arange(cells).reshape(transitions, fixedTokens));
  }

  void write(WeightWriter out) {
    out.vector(Arrays.stream(tables).map(WeightWriter::values).toArray(float[][]::new));
  }
}
