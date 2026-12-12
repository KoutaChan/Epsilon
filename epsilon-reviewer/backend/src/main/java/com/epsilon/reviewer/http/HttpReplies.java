package com.epsilon.reviewer.http;

import com.epsilon.reviewer.api.StoredDocument;
import com.epsilon.reviewer.document.ResultWriter;
import com.epsilon.reviewer.error.ErrorBody;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.json.Json;
import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.zip.GZIPInputStream;

/** リクエスト 1 つへの応答を書く（JSON・空・文書・添付・エラー）。送り始めた後はエラーを書かない（呼び出し元がログに残して接続を閉じる）。 */
final class HttpReplies {
  private static final String JSON_TYPE = "application/json; charset=utf-8";

  private final HttpExchange exchange;
  private boolean committed;

  HttpReplies(HttpExchange exchange) {
    this.exchange = exchange;
  }

  /** ステータス行を送り始めたなら true。 */
  boolean committed() {
    return committed;
  }

  void json(byte[] body) throws IOException {
    sendJson(200, body);
  }

  void empty() throws IOException {
    exchange.getResponseHeaders().set("Cache-Control", "no-store");
    start(204, -1);
  }

  /**
   * 解析結果の文書を送る。文書は形式の番号と id ごとに変わらないので ETag は W/"&lt;形式&gt;-&lt;id&gt;" とし、合えば中身を読まずに
   * 304 を返す。gzip を受け付ける相手には保存した gzip のまま送り、受け付けない相手には展開して送る。
   */
  void document(StoredDocument document) throws IOException {
    Headers request = exchange.getRequestHeaders();
    String tag = "W/\"" + ResultWriter.FORMAT + "-" + document.id().value() + "\"";
    if (HttpRequests.matchesETag(request, tag)) {
      documentHeaders(tag);
      notModified();
      return;
    }
    byte[] gzip = document.gzip().get();
    documentHeaders(tag);
    if (HttpRequests.accepts(request, "gzip")) {
      exchange.getResponseHeaders().set("Content-Encoding", "gzip");
      send(200, gzip, false);
      return;
    }
    start(200, 0);
    try (var json = new GZIPInputStream(new ByteArrayInputStream(gzip));
        OutputStream out = exchange.getResponseBody()) {
      json.transferTo(out);
    }
  }

  private void documentHeaders(String tag) {
    Headers headers = exchange.getResponseHeaders();
    headers.set("Content-Type", JSON_TYPE);
    headers.set("Cache-Control", "private, no-cache");
    headers.set("ETag", tag);
    headers.set("Vary", "Accept-Encoding");
  }

  /** Web 用の書き出しをダウンロードさせる（保存した gzip のまま）。中身を読めなければ、添付のヘッダーを付けずにエラーを返す。 */
  void attachment(StoredDocument document) throws IOException {
    byte[] gzip = document.gzip().get();
    Headers headers = exchange.getResponseHeaders();
    headers.set("Content-Type", "application/gzip");
    headers.set(
        "Content-Disposition",
        "attachment; filename=\"" + document.id().value() + ".epsilon-reviewer.json.gz\"");
    headers.set("Cache-Control", "no-store");
    send(200, gzip, false);
  }

  /**
   * エラーの本文 {"error":{code, message}} を送る。送り始めた後なら書かない。
   *
   * @return 書いたなら true
   */
  boolean error(ErrorCode code, String message) throws IOException {
    if (committed) return false;
    sendJson(code.status(), Json.write(new Envelope(ErrorBody.of(code, message))));
    return true;
  }

  /** @param head true なら本文を送らず、長さだけを書く（HEAD） */
  void send(int status, byte[] body, boolean head) throws IOException {
    if (head) {
      exchange.getResponseHeaders().set("Content-Length", Integer.toString(body.length));
      start(status, -1);
      return;
    }
    start(status, body.length == 0 ? -1 : body.length);
    if (body.length > 0)
      try (OutputStream out = exchange.getResponseBody()) {
        out.write(body);
      }
  }

  void notModified() throws IOException {
    start(304, -1);
  }

  /** JSON の本文を、キャッシュさせない指定を付けて送る。 */
  private void sendJson(int status, byte[] body) throws IOException {
    Headers headers = exchange.getResponseHeaders();
    headers.set("Content-Type", JSON_TYPE);
    headers.set("Cache-Control", "no-store");
    send(status, body, false);
  }

  /**
   * ステータス行とヘッダーを送る。この後はエラーを書かない。
   *
   * @param length 本文の長さ。0 なら長さを決めずに送り、-1 なら本文なし
   */
  private void start(int status, long length) throws IOException {
    committed = true;
    exchange.sendResponseHeaders(status, length);
  }

  /** HTTP のエラー応答の JSON（{"error": ...}）。 */
  private record Envelope(ErrorBody error) {}
}
