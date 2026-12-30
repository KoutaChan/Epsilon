package com.epsilon.reviewer.api;

import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.json.StrictRecords;
import com.epsilon.reviewer.store.StoredResult;
import com.google.gson.JsonObject;
import java.net.URI;
import java.util.Arrays;
import java.util.function.Consumer;
import java.util.function.Function;

/**
 * 画面が呼べる操作 1 つ（protocol/commands.ts の COMMANDS の 1 項目）。
 *
 * @param requestType 要求のフィールドを読む record
 * @param replyType 応答の種類
 * @param route HTTP のルート。デスクトップだけの操作は null
 * @param stdio デスクトップアプリから stdio で呼べるか
 */
public record Operation<Q extends Record>(
    String name,
    Class<Q> requestType,
    Class<? extends Reply> replyType,
    Function<Call<Q>, Reply> handler,
    Route route,
    boolean stdio) {
  /** HTTP のルートを呼べる相手。 */
  public enum Audience {
    /** 誰でも。Cookie は読まない。 */
    PUBLIC,
    /** Cookie で見分けたオーナー。Cookie が無ければ発行する。 */
    OWNER,
    /** 共有リンクの id を知っている人。Cookie は読まない。 */
    SHARE
  }

  /** @param path パスのテンプレート。{名前} の部分には、要求の同じ名前のフィールドが入る */
  public record Route(String method, String path, Audience audience) {}

  /** 要求の本文。 */
  public enum RequestBody {
    /** 本文なし。 */
    NONE,
    /** 要求のフィールドのうち、パスに無いものの JSON。 */
    JSON,
    /** 牌譜のバイト列。 */
    BINARY
  }

  /** 牌譜のバイト列を本文で受け取る操作の要求。 */
  record Upload() {}

  /**
   * 操作への 1 回の呼び出し。
   *
   * @param owner 呼んだオーナー。{@link Audience#OWNER} でないルートからの呼び出しでは null
   * @param body {@link RequestBody#BINARY} の本文。ほかの操作では null
   * @param origin 画面を公開している origin。stdio からの呼び出しでは null
   */
  public record Call<Q>(OwnerId owner, Q request, byte[] body, URI origin) {}

  static <Q extends Record> Operation<Q> json(
      String name, Class<Q> type, Function<Call<Q>, Object> handler) {
    return new Operation<>(
        name, type, Reply.Json.class, call -> new Reply.Json(handler.apply(call)), null, false);
  }

  static <Q extends Record> Operation<Q> empty(
      String name, Class<Q> type, Consumer<Call<Q>> handler) {
    return new Operation<>(
        name,
        type,
        Reply.Empty.class,
        call -> {
          handler.accept(call);
          return new Reply.Empty();
        },
        null,
        false);
  }

  static <Q extends Record> Operation<Q> document(
      String name, Class<Q> type, Function<Call<Q>, StoredResult> handler) {
    return new Operation<>(
        name,
        type,
        Reply.Document.class,
        call -> new Reply.Document(handler.apply(call)),
        null,
        false);
  }

  static <Q extends Record> Operation<Q> attachment(
      String name, Class<Q> type, Function<Call<Q>, StoredResult> handler) {
    return new Operation<>(
        name,
        type,
        Reply.Attachment.class,
        call -> new Reply.Attachment(handler.apply(call)),
        null,
        false);
  }

  Operation<Q> http(String method, String path, Audience audience) {
    return new Operation<>(
        name, requestType, replyType, handler, new Route(method, path, audience), stdio);
  }

  Operation<Q> overStdio() {
    return new Operation<>(name, requestType, replyType, handler, route, true);
  }

  public RequestBody requestBody() {
    if (requestType == Upload.class) return RequestBody.BINARY;
    boolean inPath =
        Arrays.stream(requestType.getRecordComponents())
            .allMatch(field -> route != null && route.path().contains("{" + field.getName() + "}"));
    return inPath ? RequestBody.NONE : RequestBody.JSON;
  }

  /**
   * 要求のフィールドを厳密に読み、操作を実行する。
   *
   * @throws ReviewerException invalid_request と、操作ごとのエラー
   */
  public Reply run(OwnerId owner, JsonObject fields, byte[] body, URI origin) {
    return handler.apply(new Call<>(owner, StrictRecords.read(fields, requestType), body, origin));
  }
}
