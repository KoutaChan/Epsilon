package com.epsilon.reviewer.view;

import com.epsilon.mahjong.tile.Face;
import com.epsilon.mahjong.tile.TileSet;
import com.epsilon.mahjong.tile.Tiles;
import java.util.Arrays;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Collectors;

/**
 * mjai の表記で書いた牌の記号。萬子・筒子・索子は数字に m・p・s を付け、赤の 5 は後ろに r を付ける。字牌は E S W N P F C。
 * 雀魂の表記（0p・1z など）は受け付けない。
 */
public final class TileCode {
  private static final Map<String, Face> FACES =
      Arrays.stream(Face.values())
          .collect(Collectors.toUnmodifiableMap(Face::mjai, Function.identity()));

  private TileCode() {}

  /** @param red 赤の 5 か */
  public static String of(int kind, boolean red) {
    return Face.of(kind, red).mjai();
  }

  /** 物理牌の記号。どの牌が赤かは、牌の集合で決まる。 */
  public static String of(TileSet tiles, int physicalId) {
    return of(Tiles.kind(physicalId), tiles.red(physicalId));
  }

  /** 牌の記号なら true。null は false。 */
  public static boolean isValid(String code) {
    return code != null && FACES.containsKey(code);
  }

  /** @throws IllegalArgumentException 牌の記号でない */
  public static Face face(String code) {
    if (!isValid(code)) throw new IllegalArgumentException("Invalid tile code: " + code);
    return FACES.get(code);
  }
}
