package com.epsilon.prism.inference;

import com.epsilon.agent.observe.ObservationBatch;
import com.epsilon.prism.inference.PolicyCheckpoint.AgariMode;

/**
 * 1 度にまとめて答える判断と、答えを書く所。答え終わるまで、頼んだ側は触らない。
 *
 * @param decisions 判断
 * @param chosen 判断ごとの、打つ手の番号を書く所
 * @param values 判断ごとの、手の価値の配列を入れる所。要らなければ null
 * @param agariMode 方策が指定する和了の順序
 */
record Request(ObservationBatch decisions, int[] chosen, float[][] values, AgariMode agariMode) {}
