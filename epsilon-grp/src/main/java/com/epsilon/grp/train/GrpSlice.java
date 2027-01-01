package com.epsilon.grp.train;

import com.epsilon.mahjong.util.SeedMixer;

/** 半荘 ID のハッシュで、半荘を学習用と検証用に分ける。分け方は学習する範囲に依らないので、検証用の半荘はどのモデルの学習にも使われない。 */
public enum GrpSlice {
  /** 学習に使う。 */
  TRAIN,
  /** 学習には使わず、早期終了の判定に使う（全体の 1/16）。 */
  STOP;

  private static final double STOP_SHARE = 1.0 / 16;
  private static final long SALT = 0x5D0F_6A1B_3C27_E849L;

  public static GrpSlice of(long gameId) {
    double unit = (SeedMixer.mix64(gameId ^ SALT) >>> 11) * 0x1.0p-53;
    return unit < STOP_SHARE ? STOP : TRAIN;
  }
}
