package com.epsilon.reviewer.http;

import com.epsilon.reviewer.api.Operation;
import com.epsilon.reviewer.api.Operation.Audience;
import com.epsilon.reviewer.api.Operations;
import com.epsilon.reviewer.api.Reply;
import com.epsilon.reviewer.document.ResultWriter;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.json.Json;
import com.epsilon.reviewer.record.RecordImporter;
import com.epsilon.reviewer.store.StoredResult;
import com.google.gson.JsonObject;
import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.net.URI;
import java.util.Map;
import java.util.zip.GZIPInputStream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** 全ての要求を受け、{@link RequestGuard} で確かめてから、操作か画面のファイルに振り分ける。 */
final class HttpRouter implements HttpHandler {
  private static final Logger LOG = LoggerFactory.getLogger(HttpRouter.class);

  /** JSON の本文の上限（バイト）。 */
  private static final int JSON_LIMIT = 16 * 1024;

  private final URI origin;
  private final RequestGuard guard;
  private final OwnerCookie cookie;
  private final RouteTable routes;
  private final StaticFiles files;

  /**
   * @param origin 画面を公開している origin（scheme://host[:port]）
   * @param port バインドしたポート
   */
  HttpRouter(URI origin, int port, Operations operations, StaticFiles files) {
    this.origin = origin;
    guard = new RequestGuard(origin, port);
    cookie = new OwnerCookie(origin.getScheme().equals("https"));
    routes = new RouteTable(operations);
    this.files = files;
  }

  @Override
  public void handle(HttpExchange http) {
    try (var exchange = new Exchange(http)) {
      try {
        guard.protect(exchange);
        if (exchange.uri().getPath().startsWith("/api/")) operate(exchange);
        else files.serve(exchange);
      } catch (ReviewerException refused) {
        exchange.error(refused.code(), refused.getMessage());
      } catch (IOException | RuntimeException failure) {
        report(exchange, failure);
        if (!exchange.started())
          exchange.error(ErrorCode.SERVER_ERROR, ErrorCode.SERVER_ERROR.message());
      }
    } catch (IOException gone) {
      LOG.debug("Could not write an error: {}", gone.toString());
    }
  }

  /** 共有リンクの id はログに残さない。 */
  private static void report(Exchange exchange, Exception failure) {
    String path = exchange.uri().getPath();
    if (RequestGuard.sharedApi(path))
      LOG.error("Could not serve a shared analysis ({}).", failure.getClass().getSimpleName());
    else if (exchange.started())
      LOG.warn(
          "The response to {} {} failed after it started: {}",
          exchange.method(),
          path,
          failure.toString());
    else LOG.error("Could not process {} {}.", exchange.method(), path, failure);
  }

  private void operate(Exchange exchange) throws IOException {
    RouteTable.Match match = routes.find(exchange.method(), exchange.uri().getRawPath());
    Operation<?> operation = match.operation();
    OwnerId owner =
        operation.route().audience() == Audience.OWNER ? cookie.resolve(exchange) : null;
    JsonObject fields = new JsonObject();
    byte[] body = null;
    switch (operation.requestBody()) {
      case NONE -> {}
      case JSON ->
          fields =
              Json.readObject(
                  exchange.body("application/json", JSON_LIMIT, ErrorCode.INVALID_REQUEST),
                  JSON_LIMIT);
      case BINARY ->
          body =
              exchange.body(
                  "application/octet-stream",
                  RecordImporter.RECORD_LIMIT,
                  ErrorCode.RECORD_TOO_LARGE);
    }
    for (Map.Entry<String, String> parameter : match.parameters().entrySet()) {
      if (fields.has(parameter.getKey()))
        throw new ReviewerException(
            ErrorCode.INVALID_REQUEST,
            "The request has an unknown field: " + parameter.getKey() + ".");
      fields.addProperty(parameter.getKey(), parameter.getValue());
    }
    switch (operation.run(owner, fields, body, origin)) {
      case Reply.Json(Object value) -> exchange.json(200, value);
      case Reply.Empty() -> {
        exchange.response().set("Cache-Control", "no-store");
        exchange.send(204);
      }
      case Reply.Document(StoredResult result) -> document(exchange, result);
      case Reply.Attachment(StoredResult result) -> attachment(exchange, result);
    }
  }

  /** 同じ形式の番号と id の文書は中身が変わらないので、相手が持っていれば読まずに済ませる。 */
  private static void document(Exchange exchange, StoredResult result) throws IOException {
    String etag = "W/\"" + ResultWriter.FORMAT + "-" + result.meta().resultId() + "\"";
    byte[] gzip = exchange.has(etag) ? null : result.document();
    Headers headers = exchange.response();
    headers.set("Content-Type", Exchange.JSON_TYPE);
    headers.set("Cache-Control", "private, no-cache");
    headers.set("ETag", etag);
    headers.set("Vary", "Accept-Encoding");
    if (gzip == null) exchange.send(304);
    else if (exchange.accepts("gzip")) {
      headers.set("Content-Encoding", "gzip");
      exchange.send(200, gzip);
    } else
      try (var text = new GZIPInputStream(new ByteArrayInputStream(gzip))) {
        exchange.stream(200, text);
      }
  }

  private static void attachment(Exchange exchange, StoredResult result) throws IOException {
    byte[] gzip = result.document();
    Headers headers = exchange.response();
    headers.set("Content-Type", "application/gzip");
    headers.set(
        "Content-Disposition",
        "attachment; filename=\"" + result.meta().resultId() + ".epsilon-reviewer.json.gz\"");
    headers.set("Cache-Control", "no-store");
    exchange.send(200, gzip);
  }
}
