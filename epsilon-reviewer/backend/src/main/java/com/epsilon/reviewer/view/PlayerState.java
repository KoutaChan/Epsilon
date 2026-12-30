package com.epsilon.reviewer.view;

import java.util.List;

/**
 * 1 つの席の表示用の局面。
 *
 * @param hand 伏せた手牌（ツモ牌を除く）。牌の種類の順で、赤の 5 は同じ種類の 5 の前に置く
 * @param draw 見えているツモ牌。無ければ null
 * @param melds 副露と暗槓（鳴いた順）
 * @param nuki 三人打ちで抜いた北の数
 */
public record PlayerState(
    int score,
    boolean riichi,
    List<String> hand,
    String draw,
    List<RiverTile> river,
    List<MeldView> melds,
    int nuki) {}
