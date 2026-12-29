package com.epsilon.reviewer.api;

import static com.epsilon.reviewer.api.Operation.Audience.OWNER;
import static com.epsilon.reviewer.api.Operation.Audience.PUBLIC;
import static com.epsilon.reviewer.api.Operation.Audience.SHARE;
import static com.epsilon.reviewer.api.Operation.attachment;
import static com.epsilon.reviewer.api.Operation.document;
import static com.epsilon.reviewer.api.Operation.empty;
import static com.epsilon.reviewer.api.Operation.json;

import com.epsilon.reviewer.analysis.AnalysisJobs;
import com.epsilon.reviewer.analysis.JobSnapshot;
import com.epsilon.reviewer.api.Operation.Call;
import com.epsilon.reviewer.api.Operation.Upload;
import com.epsilon.reviewer.document.ModelInfo;
import com.epsilon.reviewer.document.RecordSummary;
import com.epsilon.reviewer.document.ResultMeta;
import com.epsilon.reviewer.error.ErrorCode;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.id.JobId;
import com.epsilon.reviewer.id.OwnerId;
import com.epsilon.reviewer.id.RecordId;
import com.epsilon.reviewer.id.ResultId;
import com.epsilon.reviewer.model.ModelCatalog;
import com.epsilon.reviewer.model.ModelKey;
import com.epsilon.reviewer.record.ImportedRecord;
import com.epsilon.reviewer.record.PreparedRecords;
import com.epsilon.reviewer.record.RecordImporter;
import com.epsilon.reviewer.scenario.ScenarioAnswer;
import com.epsilon.reviewer.scenario.ScenarioEdits;
import com.epsilon.reviewer.scenario.ScenarioQuery;
import com.epsilon.reviewer.scenario.ScenarioService;
import com.epsilon.reviewer.store.ResultStore;
import com.epsilon.reviewer.store.StoredResult;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.util.List;

/** 操作の表。HTTP と stdio は同じ表を使うので、要求の読み方と応答はどちらの入口でも同じになる。 */
public final class Operations {
  private final PreparedRecords records;
  private final RecordImporter importer;
  private final AnalysisJobs analyses;
  private final ResultStore store;
  private final ScenarioService scenarios;
  private final List<Operation<?>> all;

  Operations(
      ModelCatalog catalog,
      PreparedRecords records,
      RecordImporter importer,
      AnalysisJobs analyses,
      ResultStore store,
      ScenarioService scenarios) {
    this.records = records;
    this.importer = importer;
    this.analyses = analyses;
    this.store = store;
    this.scenarios = scenarios;
    all =
        List.of(
            json("models", None.class, call -> catalog.view())
                .http("GET", "/api/models", PUBLIC)
                .overStdio(),
            json("history", None.class, this::history)
                .http("GET", "/api/history", OWNER)
                .overStdio(),
            json("importBytes", Upload.class, call -> importer.bytes(call.owner(), call.body()))
                .http("POST", "/api/records", OWNER)
                .overStdio(),
            json("importFile", FileRequest.class, this::importFile).overStdio(),
            json("importTenhou", UrlRequest.class, this::importTenhou)
                .http("POST", "/api/records/tenhou", OWNER)
                .overStdio(),
            json("importStored", ResultRequest.class, this::importStored)
                .http("POST", "/api/results/{resultId}/record", OWNER)
                .overStdio(),
            empty("discardRecord", RecordRequest.class, this::discardRecord)
                .http("DELETE", "/api/records/{recordId}", OWNER)
                .overStdio(),
            json("startAnalysis", AnalysisRequest.class, this::startAnalysis)
                .http("POST", "/api/analyses", OWNER)
                .overStdio(),
            json("job", JobRequest.class, this::job)
                .http("GET", "/api/jobs/{jobId}", OWNER)
                .overStdio(),
            json("cancelJob", JobRequest.class, this::cancelJob)
                .http("POST", "/api/jobs/{jobId}/cancel", OWNER)
                .overStdio(),
            document("result", ResultRequest.class, this::owned)
                .http("GET", "/api/results/{resultId}", OWNER)
                .overStdio(),
            empty("deleteResult", ResultRequest.class, this::deleteResult)
                .http("DELETE", "/api/results/{resultId}", OWNER)
                .overStdio(),
            attachment("downloadResult", ResultRequest.class, this::owned)
                .http("GET", "/api/results/{resultId}/download", OWNER),
            empty("exportResult", ExportRequest.class, this::exportResult).overStdio(),
            json("shareLink", ResultRequest.class, this::shareLink)
                .http("GET", "/api/results/{resultId}/share", OWNER),
            document("sharedResult", ResultRequest.class, call -> shared(call.request().resultId()))
                .http("GET", "/api/shares/{resultId}", SHARE),
            json("scenario", ScenarioRequest.class, this::scenario)
                .http("POST", "/api/results/{resultId}/scenario", OWNER)
                .overStdio(),
            json("sharedScenario", ScenarioRequest.class, this::sharedScenario)
                .http("POST", "/api/shares/{resultId}/scenario", SHARE));
  }

  /** 全ての操作。並びは protocol/commands.ts と同じ。 */
  public List<Operation<?>> all() {
    return all;
  }

  private History history(Call<None> call) {
    return new History(store.history(call.owner()).stream().map(History.Entry::of).toList());
  }

  private ImportedRecord importFile(Call<FileRequest> call) {
    return importer.file(call.owner(), path(call.request().path()));
  }

  private ImportedRecord importTenhou(Call<UrlRequest> call) {
    return importer.tenhou(call.owner(), call.request().url());
  }

  private ImportedRecord importStored(Call<ResultRequest> call) {
    return importer.bytes(call.owner(), owned(call).record());
  }

  private void discardRecord(Call<RecordRequest> call) {
    records.discard(call.owner(), RecordId.parse(call.request().recordId()));
  }

  private JobSnapshot startAnalysis(Call<AnalysisRequest> call) {
    AnalysisRequest request = call.request();
    return analyses.submit(
        call.owner(),
        RecordId.parse(request.recordId()),
        new ModelKey(request.modelId(), request.revision()));
  }

  private JobSnapshot job(Call<JobRequest> call) {
    return analyses.snapshot(call.owner(), JobId.parse(call.request().jobId()));
  }

  private JobSnapshot cancelJob(Call<JobRequest> call) {
    return analyses.cancel(call.owner(), JobId.parse(call.request().jobId()));
  }

  private void deleteResult(Call<ResultRequest> call) {
    ResultId id = ResultId.parse(call.request().resultId(), ErrorCode.RESULT_NOT_FOUND);
    store.delete(call.owner(), id);
    scenarios.forget(id);
  }

  private void exportResult(Call<ExportRequest> call) {
    owned(call.owner(), call.request().resultId()).export(path(call.request().path()));
  }

  private ShareLink shareLink(Call<ResultRequest> call) {
    return new ShareLink(call.origin() + "/?share=" + owned(call).meta().resultId());
  }

  private ScenarioAnswer scenario(Call<ScenarioRequest> call) {
    return scenarios.answer(owned(call.owner(), call.request().resultId()), call.request().query());
  }

  private ScenarioAnswer sharedScenario(Call<ScenarioRequest> call) {
    return scenarios.answer(shared(call.request().resultId()), call.request().query());
  }

  private StoredResult owned(Call<ResultRequest> call) {
    return owned(call.owner(), call.request().resultId());
  }

  private StoredResult owned(OwnerId owner, String resultId) {
    return store.find(owner, ResultId.parse(resultId, ErrorCode.RESULT_NOT_FOUND));
  }

  private StoredResult shared(String resultId) {
    return store.shared(ResultId.parse(resultId, ErrorCode.SHARE_NOT_FOUND));
  }

  private static Path path(String text) {
    try {
      return Path.of(text);
    } catch (InvalidPathException failure) {
      throw new ReviewerException(ErrorCode.INVALID_REQUEST, "path is not a valid path.");
    }
  }

  private record None() {}

  /** @param path 取り込むファイルの絶対パス */
  private record FileRequest(String path) {}

  /** @param url 天鳳の牌譜の URL */
  private record UrlRequest(String url) {}

  private record RecordRequest(String recordId) {}

  private record AnalysisRequest(String recordId, String modelId, String revision) {}

  private record JobRequest(String jobId) {}

  private record ResultRequest(String resultId) {}

  /** @param path 書き出すファイルの絶対パス */
  private record ExportRequest(String resultId, String path) {}

  /** フィールドの意味は {@link ScenarioQuery} と同じ。 */
  private record ScenarioRequest(
      String resultId, int round, int eventIndex, int seat, ScenarioEdits edits, Integer call) {
    ScenarioQuery query() {
      return new ScenarioQuery(round, eventIndex, seat, edits, call);
    }
  }

  /** 解析の履歴。新しい解析が先に並ぶ。 */
  record History(List<Entry> results) {
    record Entry(String resultId, String createdAt, RecordSummary record, ModelInfo model) {
      static Entry of(ResultMeta meta) {
        return new Entry(meta.resultId(), meta.createdAt(), meta.record(), meta.model());
      }
    }
  }

  record ShareLink(String url) {}
}
