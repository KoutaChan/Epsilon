package com.epsilon.reviewer.api;

/** 操作の応答。種類は操作の {@link ResponseBody} と同じ。送り方は、入口（HTTP と stdio）が種類ごとに決める。 */
public sealed interface Reply {
  /** この応答の本文の種類。 */
  ResponseBody body();

  /** @param value JSON にして返す record */
  record Json(Object value) implements Reply {
    @Override
    public ResponseBody body() {
      return ResponseBody.JSON;
    }
  }

  /** 本文の無い応答。 */
  record Empty() implements Reply {
    @Override
    public ResponseBody body() {
      return ResponseBody.EMPTY;
    }
  }

  /** 解析結果の文書を、保存した gzip のまま返す応答。 */
  record Document(StoredDocument document) implements Reply {
    @Override
    public ResponseBody body() {
      return ResponseBody.DOCUMENT;
    }
  }

  /** 解析結果の文書を、HTTP のダウンロードとして返す応答。 */
  record Attachment(StoredDocument document) implements Reply {
    @Override
    public ResponseBody body() {
      return ResponseBody.ATTACHMENT;
    }
  }
}
