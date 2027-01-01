package com.epsilon.prism.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import com.epsilon.agent.facts.MahjongTileRelation;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.InputSchema.RelationAttribute;
import java.util.function.Supplier;

/**
 * トークンの組（クエリ i、キー j）の関係のコード。
 *
 * <p>組ごとに 4 bit のコードを {@link #SEGMENTS} 個作り、下位から順に INT16 の 2 ワードに詰める。s 番目のコード c は、バイアスの表の行
 * 16s + c を引く。当てはまらないコードは 0。整数だけで作るので、どのデバイスでも同じ値になる。
 *
 * <p>属性の値は、入力の形式が書いた値のまま使う（0 は無し、番号は番号 + 1）。イベントの無い位置は、属性が全て 0 のイベントとして作り、Attention
 * のマスクで外す。
 *
 * <ol start="0">
 *   <li>型の組: 4·型(i) + 型(j)。型は {@link TokenType} の順。
 *   <li>牌の関係の前半: 両方に牌があり、関係の種類（{@link MahjongTileRelation}）c が 15 未満なら c + 1。
 *   <li>牌の関係の後半: 両方に牌があり、c が 15 以上なら c − 14。
 *   <li>席: 両方に持ち主があれば 1 + (持ち主(j) − 持ち主(i) + S) mod S、j だけなら S + 持ち主(j)、i だけなら 2S + 持ち主(i)。S は席の数。
 *   <li>立直: キーがイベントなら 1 + 前後(番号(j), 立直(j)) + 4·[番号(j) &gt; 最後の打牌(i)]。最後の打牌の無い i では最後の項は 0。
 *       クエリがイベントでキーが席なら 9 + 前後(番号(i), 立直(j))。前後は、立直が無ければ 0、立直の前・宣言・後で 1・2・3。
 *   <li>時間: 両方がイベントなら 5 + 符号(δ)·段(|δ|)。δ = 番号(j) − 番号(i) で、段は |δ| が 0・1・2〜3・4〜7・8 以上のとき 0〜4。
 *       クエリがイベントでなくキーがイベントなら 10 + [d ≥ 5] + [d ≥ 9] + [d ≥ 17]。d は今からの距離で、直前のイベントが 1。
 *   <li>繋がりと安全度: 両方がイベントなら、i の繋がりが j のとき 1、j の繋がりが i のとき 2。席 → 牌で席が相手なら
 *       3 + その相手から見た牌の安全度、牌 → 席で席が相手なら 7 + その相手から見た牌の安全度。
 * </ol>
 */
public final class RelationCodes {

  /** 組ごとのコードの数。 */
  public static final int SEGMENTS = 7;

  private static final int BITS = 4;

  /** 1 つのコードの値の数。 */
  public static final int ENTRIES = 1 << BITS;

  /** バイアスの表の行の数。 */
  public static final int ROWS = SEGMENTS * ENTRIES;

  /** INT16 の 1 ワードが表せる値の数。 */
  private static final int WORD = 1 << Short.SIZE;

  /** 自分の席を表す持ち主の値。これより大きい値は相手。 */
  private static final int SELF = 1;

  private final NetworkInputs inputs;
  private final InputFormat format;
  private final int queries;

  private RelationCodes(NetworkInputs inputs, int queries) {
    this.inputs = inputs;
    this.queries = queries;
    format = inputs.format();
  }

  /** 先頭の queries 個のトークンをクエリに、全てのトークンをキーにしたコード [行, queries, S, 2]（INT16）。 */
  static NDArray of(NetworkInputs inputs, int queries) {
    var codes = new RelationCodes(inputs, queries);
    return Context.scoped(
        inputs.manager(),
        scope -> {
          NDArray low =
              codes
                  .shifted(scope, codes::tiles, 1)
                  .addi(codes.shifted(scope, codes::types, 0))
                  .addi(codes.shifted(scope, codes::seats, 3));
          NDArray high =
              codes
                  .shifted(scope, codes::riichi, 0)
                  .addi(codes.shifted(scope, codes::time, 1))
                  .addi(codes.shifted(scope, codes::links, 2));
          // 符号なしの 16 bit の値を、INT16 に入る 2 の補数に直す。
          NDArray signed = low.sub(integer(low.gte(WORD / 2)).mul(WORD));
          return NDArrays.stack(new NDList(signed, high), 3).toType(DataType.INT16, false);
        });
  }

  /** コードを区切りの中で作り、ワードの下から position 番目の 4 bit に置く。 */
  private NDArray shifted(NDManager scope, Supplier<NDArray> code, int position) {
    return Context.scoped(
        scope,
        part -> code.get().mul(1 << BITS * position),
        inputs.get(Tensor.RELATION),
        inputs.index().tokenTypes(),
        inputs.index().tileRelations());
  }

  /**
   * トークンの値を、組の両側に向けたもの。
   *
   * @param query クエリの側 [行, クエリ, 1]
   * @param key キーの側 [行, 1, S]
   */
  private record Sides(NDArray query, NDArray key) {

    NDArray both() {
      return query.gt(0).logicalAnd(key.gt(0));
    }

    /** クエリの型が first、キーの型が second の組か。 */
    NDArray are(TokenType first, TokenType second) {
      return query.eq(first.ordinal()).logicalAnd(key.eq(second.ordinal()));
    }
  }

  private Sides sides(NDArray values) {
    return new Sides(Context.span(values, 0, queries).expandDims(2), values.expandDims(1));
  }

  private Sides sides(RelationAttribute attribute) {
    return sides(inputs.relation(attribute, 0));
  }

  private Sides tokenTypes() {
    return sides(inputs.index().tokenTypes().expandDims(0));
  }

  private NDArray types() {
    Sides type = tokenTypes();
    return type.query().mul(TokenType.values().length).add(type.key());
  }

  /** 牌の関係の前半と後半の、2 つのコード。 */
  private NDArray tiles() {
    Sides tile = sides(RelationAttribute.TILE);
    NDArray related = inputs.index().related(tile.query(), tile.key());
    NDArray second = related.sub(ENTRIES - 1).mul(ENTRIES);
    return NDArrays.where(related.lt(ENTRIES), related, second);
  }

  private NDArray seats() {
    int seats = format.seats();
    Sides owner = sides(RelationAttribute.OWNER);
    NDArray relative = owner.key().sub(owner.query()).add(seats).mod(seats).add(1);
    // 持ち主の無い側の値は 0 なので、片方だけにあれば、足した値がその持ち主になる。
    NDArray single =
        owner
            .key()
            .add(owner.query())
            .add(integer(owner.key().gt(0)).mul(seats))
            .add(integer(owner.query().gt(0)).mul(2 * seats));
    return NDArrays.where(owner.both(), relative, single);
  }

  private NDArray riichi() {
    Sides type = tokenTypes();
    Sides event = sides(RelationAttribute.EVENT);
    NDArray riichi = sides(RelationAttribute.OWNER_RIICHI_EVENT).key();
    NDArray discard = sides(RelationAttribute.OWNER_LAST_DISCARD_EVENT).query();
    NDArray later = integer(discard.gt(0).logicalAnd(event.key().gt(discard)));
    NDArray events = later.mul(4).add(phase(event.key(), riichi)).add(1);
    NDArray seats = phase(event.query(), riichi).add(9);
    return events
        .mul(integer(type.key().eq(TokenType.EVENT.ordinal())))
        .add(seats.mul(integer(type.are(TokenType.EVENT, TokenType.SEAT))));
  }

  /** 番号が立直のイベントの前か後か。立直が無ければ 0、前・宣言・後で 1・2・3。 */
  private static NDArray phase(NDArray number, NDArray riichi) {
    return integer(number.gte(riichi))
        .add(integer(number.gt(riichi)))
        .add(1)
        .mul(integer(riichi.gt(0)));
  }

  private NDArray time() {
    Sides type = tokenTypes();
    Sides event = sides(RelationAttribute.EVENT);
    NDArray delta = event.key().sub(event.query());
    NDArray between = delta.sign().mul(reached(delta.abs(), 1, 2, 4, 8)).add(5);
    // 局のトークンの番号は、最後のイベントの次を指す。
    NDArray now = Context.span(event.query(), 0, 1);
    NDArray age = reached(now.sub(event.key()), 5, 9, 17).add(10);
    NDArray both = type.are(TokenType.EVENT, TokenType.EVENT);
    NDArray keyOnly =
        type.query()
            .neq(TokenType.EVENT.ordinal())
            .logicalAnd(type.key().eq(TokenType.EVENT.ordinal()));
    return between.mul(integer(both)).add(age.mul(integer(keyOnly)));
  }

  /** 値が届いた下限の数。 */
  private static NDArray reached(NDArray value, int... bounds) {
    NDArray count = integer(value.gte(bounds[0]));
    for (int i = 1; i < bounds.length; i++) count = count.add(integer(value.gte(bounds[i])));
    return count;
  }

  private NDArray links() {
    Sides type = tokenTypes();
    Sides event = sides(RelationAttribute.EVENT);
    Sides link = sides(RelationAttribute.LINK);
    Sides owner = sides(RelationAttribute.OWNER);
    NDArray forward = link.query().gt(0).logicalAnd(link.query().eq(event.key()));
    NDArray backward =
        link.key().gt(0).logicalAnd(link.key().eq(event.query())).logicalAnd(forward.logicalNot());
    NDArray linked =
        integer(forward)
            .add(integer(backward).mul(2))
            .mul(integer(type.are(TokenType.EVENT, TokenType.EVENT)));
    NDArray seatToTile =
        type.are(TokenType.SEAT, TokenType.TILE).logicalAnd(owner.query().gt(SELF));
    NDArray tileToSeat = type.are(TokenType.TILE, TokenType.SEAT).logicalAnd(owner.key().gt(SELF));
    NDArray fromSeat = null;
    NDArray fromTile = null;
    int opponents = format.relation().spec(RelationAttribute.SAFETY).repeats();
    for (int opponent = 0; opponent < opponents; opponent++) {
      Sides safety = sides(inputs.relation(RelationAttribute.SAFETY, opponent));
      int id = SELF + 1 + opponent;
      fromSeat = sum(fromSeat, integer(owner.query().eq(id)).mul(safety.key()));
      fromTile = sum(fromTile, integer(owner.key().eq(id)).mul(safety.query()));
    }
    return linked
        .add(fromSeat.add(3).mul(integer(seatToTile)))
        .add(fromTile.add(7).mul(integer(tileToSeat)));
  }

  private static NDArray sum(NDArray total, NDArray added) {
    return total == null ? added : total.add(added);
  }

  private static NDArray integer(NDArray condition) {
    return condition.toType(DataType.INT32, false);
  }
}
