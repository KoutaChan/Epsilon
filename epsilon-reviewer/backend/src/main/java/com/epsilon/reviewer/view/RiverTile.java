package com.epsilon.reviewer.view;

/**
 * 河の 1 枚。
 *
 * @param riichi 立直の宣言牌か
 * @param called 鳴かれた牌か（鳴かれても河に残して数える）
 */
public record RiverTile(String tile, boolean tsumogiri, boolean riichi, boolean called) {
  /** 鳴かれた印を付けたコピーを返す。 */
  RiverTile asCalled() {
    return new RiverTile(tile, tsumogiri, riichi, true);
  }
}
