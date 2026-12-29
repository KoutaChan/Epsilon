package com.epsilon.reviewer.api;

import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.JobId;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.RecordId;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.json.StrictRecords;
import com.epsilon.reviewer.model.ModelKey;
import com.google.gson.JsonObject;
import java.net.URI;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;

/**
 * 操作とリクエストのフィールドを受けて、Reviewer の対応するメソッドを呼び、応答を返す。switch は Command の全ての操作を網羅する。HTTP と stdio は
 * 同じ振り分けを使うので、リクエストの読み方と応答の種類はどちらの入口でも同じになる。
 */
public final class Dispatcher {
  private final Reviewer reviewer;
  private final URI shareOrigin;

  /** @param shareOrigin 共有リンクの origin（scheme://authority）。stdio からは共有の操作を呼べないので、stdio では null */
  public Dispatcher(Reviewer reviewer, URI shareOrigin) {
    this.reviewer = reviewer;
    this.shareOrigin = shareOrigin;
  }

  /**
   * リクエストのフィールドを {@code command.requestType()} の record に厳密に読み、操作を実行する。
   *
   * @param fields リクエストのフィールド。HTTP ではパスに埋めた値と JSON の本文、stdio ではフレームの request
   * @param body バイト列で牌譜を取り込む操作（{@code importBytes}）で送られた牌譜。ほかの操作では null
   * @return {@code command.responseBody()} の種類の応答
   * @throws ReviewerException invalid_request（フィールドがリクエストの形に合わない）、または操作ごとのエラー
   */
  public Reply dispatch(Command command, Caller caller, JsonObject fields, byte[] body) {
    Record request = StrictRecords.read(fields, command.requestType());
    Reply reply = run(command, caller, request, body);
    if (reply.body() != command.responseBody())
      throw new IllegalStateException(command.wireName() + " answered with " + reply.body() + ".");
    return reply;
  }

  private Reply run(Command command, Caller caller, Record request, byte[] body) {
    return switch (command) {
      case MODELS -> new Reply.Json(reviewer.models());
      case HISTORY -> new Reply.Json(reviewer.history(owner(caller)));
      case IMPORT_BYTES -> new Reply.Json(reviewer.importBytes(owner(caller), body));
      case IMPORT_FILE ->
          new Reply.Json(
              reviewer.importFile(owner(caller), path(((FileImportRequest) request).path())));
      case IMPORT_TENHOU ->
          new Reply.Json(
              reviewer.importTenhou(owner(caller), ((TenhouImportRequest) request).url()));
      case IMPORT_STORED -> new Reply.Json(reviewer.importStored(owner(caller), result(request)));
      case DISCARD_RECORD -> {
        reviewer.discardRecord(owner(caller), RecordId.parse(((RecordRequest) request).recordId()));
        yield new Reply.Empty();
      }
      case START_ANALYSIS -> {
        var analysis = (AnalysisRequest) request;
        yield new Reply.Json(
            reviewer.startAnalysis(
                owner(caller),
                RecordId.parse(analysis.recordId()),
                new ModelKey(analysis.modelId(), analysis.revision())));
      }
      case JOB -> new Reply.Json(reviewer.job(owner(caller), job(request)));
      case CANCEL_JOB -> new Reply.Json(reviewer.cancelJob(owner(caller), job(request)));
      case RESULT -> new Reply.Document(reviewer.result(owner(caller), result(request)));
      case DOWNLOAD_RESULT -> new Reply.Attachment(reviewer.result(owner(caller), result(request)));
      case DELETE_RESULT -> {
        reviewer.deleteResult(owner(caller), result(request));
        yield new Reply.Empty();
      }
      case EXPORT_RESULT -> {
        var export = (ExportRequest) request;
        reviewer.exportResult(owner(caller), owned(export.resultId()), path(export.path()));
        yield new Reply.Empty();
      }
      case SHARE_LINK -> {
        ResultId id = reviewer.shareable(owner(caller), result(request));
        yield new Reply.Json(new ShareLink(shareOrigin + "/?share=" + id.value()));
      }
      case SHARED_RESULT ->
          new Reply.Document(reviewer.sharedResult(shared(((ResultRequest) request).resultId())));
      case SCENARIO -> {
        var scenario = (ScenarioRequest) request;
        yield new Reply.Json(
            reviewer.scenario(owner(caller), owned(scenario.resultId()), scenario.query()));
      }
      case SHARED_SCENARIO -> {
        var scenario = (ScenarioRequest) request;
        yield new Reply.Json(
            reviewer.sharedScenario(shared(scenario.resultId()), scenario.query()));
      }
    };
  }

  private static OwnerId owner(Caller caller) {
    if (caller instanceof Caller.Owner owner) return owner.owner();
    throw new IllegalStateException("The command needs the result owner.");
  }

  private static JobId job(Record request) {
    return JobId.parse(((JobRequest) request).jobId());
  }

  private static ResultId result(Record request) {
    return owned(((ResultRequest) request).resultId());
  }

  /** オーナーとして開く結果の id。形が違えば result_not_found。 */
  private static ResultId owned(String id) {
    return ResultId.parse(id, ErrorCode.RESULT_NOT_FOUND);
  }

  /** 共有リンクで開く結果の id。形が違えば share_not_found。 */
  private static ResultId shared(String id) {
    return ResultId.parse(id, ErrorCode.SHARE_NOT_FOUND);
  }

  private static Path path(String text) {
    try {
      return Path.of(text);
    } catch (InvalidPathException failure) {
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, "path is not a valid path.");
    }
  }
}
