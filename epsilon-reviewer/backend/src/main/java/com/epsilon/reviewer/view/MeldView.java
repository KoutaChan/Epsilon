package com.epsilon.reviewer.view;

import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.action.Meld.AkaSource;
import com.epsilon.mahjong.action.Meld.RelativeSource;
import com.epsilon.mahjong.tile.Tiles;
import java.util.ArrayList;
import java.util.List;

/**
 * 表示用の副露。
 *
 * @param type CHI・PON・DAIMINKAN・ANKAN・KAKAN のどれか
 * @param tiles 表示の順に並べた牌。チー・ポンは 3 枚、槓は 4 枚
 * @param from 鳴いた相手の席（絶対席）。暗槓は -1
 * @param calledIndex 横向きの牌の位置。上家から鳴いたら 0、対面からなら 1、下家からなら最後。暗槓は -1
 * @param addedIndex 加槓で加えた牌の位置（常に 3）。加槓でなければ -1
 */
public record MeldView(String type, List<String> tiles, int from, int calledIndex, int addedIndex) {
  /**
   * 面子の表示を作る。手から出した赤の 5 は、鳴いた牌を除いた最初の 5 に付ける。
   *
   * @param owner 面子を持つ席
   * @param seats 席の数
   */
  public static MeldView of(Meld meld, int owner, int seats) {
    boolean added = meld.type() == Meld.Type.KAKAN;
    boolean called = meld.source() != RelativeSource.NONE;
    boolean calledInMeld = called;
    boolean redFromHand = meld.aka() == AkaSource.CONSUMED_HAND_TILE;
    List<String> tiles = new ArrayList<>(Tiles.COPIES);
    for (int i = 0; i < meld.size() - (added ? 1 : 0); i++) {
      int kind = meld.tile(i);
      if (calledInMeld && kind == meld.called()) {
        calledInMeld = false;
        continue;
      }
      boolean red = redFromHand && Tiles.contains(Tiles.FIVES, kind);
      redFromHand &= !red;
      tiles.add(TileCode.of(kind, red));
    }
    int calledIndex =
        switch (meld.source()) {
          case NONE -> -1;
          case KAMICHA -> 0;
          case TOIMEN -> 1;
          case SHIMOCHA -> tiles.size();
        };
    if (called)
      tiles.add(calledIndex, TileCode.of(meld.called(), meld.aka() == AkaSource.CALLED_TILE));
    int addedIndex = added ? tiles.size() : -1;
    if (added) tiles.add(TileCode.of(meld.base(), meld.aka() == AkaSource.ADDED_KAN_TILE));
    return new MeldView(
        meld.type().name(),
        List.copyOf(tiles),
        called ? meld.source().seat(owner, seats) : -1,
        calledIndex,
        addedIndex);
  }
}
