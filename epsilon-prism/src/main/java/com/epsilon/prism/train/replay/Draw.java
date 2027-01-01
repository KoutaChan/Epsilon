package com.epsilon.prism.train.replay;

import com.epsilon.prism.train.compare.Comparison;

/**
 * 1 本のネットワークが引いた比較。
 *
 * @param fresh そのネットワークが初めて読む比較か
 */
public record Draw(Comparison[] rows, boolean[] fresh) {}
