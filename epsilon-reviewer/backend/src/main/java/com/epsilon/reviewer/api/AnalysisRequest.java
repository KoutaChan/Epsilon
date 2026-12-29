package com.epsilon.reviewer.api;

/**
 * 解析を始めるリクエスト。
 *
 * @param recordId 取り込んだ牌譜の id
 * @param modelId 使うモデルの名前
 * @param revision 使うモデルの revision
 */
public record AnalysisRequest(String recordId, String modelId, String revision) {}
