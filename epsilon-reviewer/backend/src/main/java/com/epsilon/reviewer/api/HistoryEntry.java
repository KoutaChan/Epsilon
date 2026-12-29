package com.epsilon.reviewer.api;

import com.epsilon.reviewer.document.ModelInfo;
import com.epsilon.reviewer.document.RecordSummary;
import com.epsilon.reviewer.store.ResultMeta;

/**
 * 履歴の 1 件。保存した解析結果の meta.json から作る。
 *
 * @param createdAt 解析した時刻（ISO-8601、UTC、ミリ秒まで）
 */
public record HistoryEntry(
    String resultId, String createdAt, RecordSummary record, ModelInfo model) {
  static HistoryEntry of(ResultMeta meta) {
    return new HistoryEntry(meta.resultId(), meta.createdAt(), meta.record(), meta.model());
  }
}
