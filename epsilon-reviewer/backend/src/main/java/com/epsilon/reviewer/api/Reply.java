package com.epsilon.reviewer.api;

import com.epsilon.reviewer.store.StoredResult;

/** 操作の応答。送り方は、入口（HTTP と stdio）が種類ごとに決める。 */
public sealed interface Reply {
  /** @param value JSON にして返す record */
  record Json(Object value) implements Reply {}

  /** 本文の無い応答。 */
  record Empty() implements Reply {}

  /** 解析結果の文書。保存した gzip のまま返す。 */
  record Document(StoredResult result) implements Reply {}

  /** ブラウザーがファイルに保存する、解析結果の文書。 */
  record Attachment(StoredResult result) implements Reply {}
}
