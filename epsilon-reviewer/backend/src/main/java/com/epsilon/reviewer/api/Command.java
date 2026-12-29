package com.epsilon.reviewer.api;

import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import java.util.stream.Collectors;

/**
 * 操作の一覧。名前・並び・HTTP のメソッドとパス・stdio で呼べるか・呼べる相手・本文の種類は、protocol/commands.ts の COMMANDS と同じにする
 * （ProtocolContractTest で突き合わせる）。HTTP のルートを書かない操作は、デスクトップだけの操作。
 */
public enum Command {
  MODELS(
      "models",
      get("/api/models"),
      true,
      EnumSet.of(Access.PUBLIC, Access.LOCAL),
      RequestBody.NONE,
      ResponseBody.JSON,
      NoRequest.class),
  /** オーナーの履歴（新しい順）。 */
  HISTORY(
      "history",
      get("/api/history"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.NONE,
      ResponseBody.JSON,
      NoRequest.class),
  IMPORT_BYTES(
      "importBytes",
      post("/api/records"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.BINARY,
      ResponseBody.JSON,
      NoRequest.class),
  /** デスクトップで牌譜のファイルを取り込む。ファイルは絶対パスで指定する。 */
  IMPORT_FILE(
      "importFile",
      true,
      EnumSet.of(Access.LOCAL),
      RequestBody.JSON,
      ResponseBody.JSON,
      FileImportRequest.class),
  IMPORT_TENHOU(
      "importTenhou",
      post("/api/records/tenhou"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.JSON,
      ResponseBody.JSON,
      TenhouImportRequest.class),
  /** 解析し直すために、保存した解析結果から元の牌譜を取り込み直す。 */
  IMPORT_STORED(
      "importStored",
      post("/api/results/{resultId}/record"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.NONE,
      ResponseBody.JSON,
      ResultRequest.class),
  DISCARD_RECORD(
      "discardRecord",
      delete("/api/records/{recordId}"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.NONE,
      ResponseBody.EMPTY,
      RecordRequest.class),
  START_ANALYSIS(
      "startAnalysis",
      post("/api/analyses"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.JSON,
      ResponseBody.JSON,
      AnalysisRequest.class),
  /** 解析の進み具合。 */
  JOB(
      "job",
      get("/api/jobs/{jobId}"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.NONE,
      ResponseBody.JSON,
      JobRequest.class),
  CANCEL_JOB(
      "cancelJob",
      post("/api/jobs/{jobId}/cancel"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.NONE,
      ResponseBody.JSON,
      JobRequest.class),
  RESULT(
      "result",
      get("/api/results/{resultId}"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.NONE,
      ResponseBody.DOCUMENT,
      ResultRequest.class),
  /** 解析結果を消す。共有も止まる。 */
  DELETE_RESULT(
      "deleteResult",
      delete("/api/results/{resultId}"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.NONE,
      ResponseBody.EMPTY,
      ResultRequest.class),
  /** Web で解析結果を書き出す（ダウンロード）。 */
  DOWNLOAD_RESULT(
      "downloadResult",
      get("/api/results/{resultId}/download"),
      false,
      EnumSet.of(Access.OWNER),
      RequestBody.NONE,
      ResponseBody.ATTACHMENT,
      ResultRequest.class),
  /** デスクトップで解析結果を書き出す。呼ぶのはメインプロセスだけ。 */
  EXPORT_RESULT(
      "exportResult",
      true,
      EnumSet.of(Access.LOCAL),
      RequestBody.JSON,
      ResponseBody.EMPTY,
      ExportRequest.class),
  SHARE_LINK(
      "shareLink",
      get("/api/results/{resultId}/share"),
      false,
      EnumSet.of(Access.OWNER),
      RequestBody.NONE,
      ResponseBody.JSON,
      ResultRequest.class),
  SHARED_RESULT(
      "sharedResult",
      get("/api/shares/{resultId}"),
      false,
      EnumSet.of(Access.SHARE),
      RequestBody.NONE,
      ResponseBody.DOCUMENT,
      ResultRequest.class),
  SCENARIO(
      "scenario",
      post("/api/results/{resultId}/scenario"),
      true,
      EnumSet.of(Access.OWNER, Access.LOCAL),
      RequestBody.JSON,
      ResponseBody.JSON,
      ScenarioRequest.class),
  /** 共有リンクでのもしも。保存した牌譜をサーバで評価し、牌譜そのものは閲覧者へ送らない。 */
  SHARED_SCENARIO(
      "sharedScenario",
      post("/api/shares/{resultId}/scenario"),
      false,
      EnumSet.of(Access.SHARE),
      RequestBody.JSON,
      ResponseBody.JSON,
      ScenarioRequest.class);

  /**
   * HTTP のルート。
   *
   * @param path パスのテンプレート。{名前} の部分には、リクエストの record の同じ名前のフィールドが入る
   */
  public record Http(String method, String path) {}

  private static final Map<String, Command> BY_WIRE_NAME =
      Arrays.stream(values())
          .collect(Collectors.toUnmodifiableMap(Command::wireName, Function.identity()));

  private final String wireName;
  private final Optional<Http> http;
  private final boolean stdio;
  private final Set<Access> access;
  private final RequestBody requestBody;
  private final ResponseBody responseBody;
  private final Class<? extends Record> requestType;

  /** HTTP のルートを持たない、デスクトップだけの操作。 */
  Command(
      String wireName,
      boolean stdio,
      EnumSet<Access> access,
      RequestBody requestBody,
      ResponseBody responseBody,
      Class<? extends Record> requestType) {
    this(wireName, Optional.empty(), stdio, access, requestBody, responseBody, requestType);
  }

  Command(
      String wireName,
      Http http,
      boolean stdio,
      EnumSet<Access> access,
      RequestBody requestBody,
      ResponseBody responseBody,
      Class<? extends Record> requestType) {
    this(wireName, Optional.of(http), stdio, access, requestBody, responseBody, requestType);
  }

  Command(
      String wireName,
      Optional<Http> http,
      boolean stdio,
      EnumSet<Access> access,
      RequestBody requestBody,
      ResponseBody responseBody,
      Class<? extends Record> requestType) {
    this.wireName = wireName;
    this.http = http;
    this.stdio = stdio;
    this.access = Collections.unmodifiableSet(access);
    this.requestBody = requestBody;
    this.responseBody = responseBody;
    this.requestType = requestType;
  }

  public String wireName() {
    return wireName;
  }

  /** HTTP のルート。デスクトップだけの操作は empty。 */
  public Optional<Http> http() {
    return http;
  }

  /** stdio で受け付けるか。 */
  public boolean stdio() {
    return stdio;
  }

  /** この操作を呼べる相手。並びは Access で宣言した順。 */
  public Set<Access> access() {
    return access;
  }

  public RequestBody requestBody() {
    return requestBody;
  }

  public ResponseBody responseBody() {
    return responseBody;
  }

  /** リクエストのフィールドを読む record の型。 */
  public Class<? extends Record> requestType() {
    return requestType;
  }

  public static Optional<Command> byWireName(String name) {
    return Optional.ofNullable(BY_WIRE_NAME.get(name));
  }

  private static Http get(String path) {
    return new Http("GET", path);
  }

  private static Http post(String path) {
    return new Http("POST", path);
  }

  private static Http delete(String path) {
    return new Http("DELETE", path);
  }
}
