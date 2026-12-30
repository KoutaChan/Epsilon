package com.epsilon.reviewer.document;

import com.epsilon.reviewer.id.OwnerId;

/**
 * 解析結果 1 件の見出し。文書の先頭に owner を除いて書き、結果ごとの meta.json にもこの形で置く。
 *
 * @param owner オーナーの id（{@link OwnerId#value()}）
 * @param createdAt 解析した時刻（ISO-8601、UTC、ミリ秒まで）
 */
public record ResultMeta(
    int format,
    String resultId,
    String owner,
    String createdAt,
    ModelInfo model,
    RecordSummary record) {}
