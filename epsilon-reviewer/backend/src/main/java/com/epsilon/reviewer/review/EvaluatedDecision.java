package com.epsilon.reviewer.review;

import java.util.List;

/**
 * 評価した 1 つの判断。
 *
 * @param candidates 合法手（最善が先頭）
 * @param chosen 牌譜の手が何番目か。牌譜に無い判断は -1
 */
public record EvaluatedDecision(List<Candidate> candidates, int chosen) {}
