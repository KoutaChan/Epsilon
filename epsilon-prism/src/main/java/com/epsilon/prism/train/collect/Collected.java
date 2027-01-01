package com.epsilon.prism.train.collect;

import com.epsilon.prism.train.compare.Comparison;

/**
 * 終わった比較と、次の局面を選ぶために使う記録。
 *
 * @param clues 枝を打つ前に分かっていた条件
 * @param cost この比較の枝で推論した判断の数
 */
record Collected(Comparison comparison, double[] clues, int cost) {}
