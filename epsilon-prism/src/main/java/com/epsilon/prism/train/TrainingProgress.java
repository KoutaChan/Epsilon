package com.epsilon.prism.train;

import com.epsilon.agent.run.Progress;

/**
 * 最後に保存した所までの進み。
 *
 * @param next 次に公開する方策の番号
 * @param rows 1 本のネットワークが読んだ比較の数
 * @param steps 更新した回数
 */
record TrainingProgress(int next, long rows, long steps) implements Progress {}
