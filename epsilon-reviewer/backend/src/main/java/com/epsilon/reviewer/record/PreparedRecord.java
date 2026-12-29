package com.epsilon.reviewer.record;

import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.RecordId;

/**
 * 取り込んで、解析を待っている牌譜。
 *
 * @param source 受け取ったままのバイト列。解析結果と一緒に保存する
 */
public record PreparedRecord(RecordId id, OwnerId owner, LoadedRecord record, byte[] source) {}
