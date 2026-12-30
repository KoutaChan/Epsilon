package com.epsilon.reviewer.api;

import com.epsilon.agent.policy.ModelFamilies;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.reviewer.analysis.AnalysisJobs;
import com.epsilon.reviewer.error.ReviewerException;
import com.epsilon.reviewer.model.ModelCatalog;
import com.epsilon.reviewer.model.ModelRegistry;
import com.epsilon.reviewer.record.PreparedRecords;
import com.epsilon.reviewer.record.RecordImporter;
import com.epsilon.reviewer.record.TenhouFetcher;
import com.epsilon.reviewer.scenario.ScenarioService;
import com.epsilon.reviewer.store.ResultStore;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** 全てのサービスを作って持ち、決まった間隔で掃除し、決まった順に閉じる。 */
public final class Reviewer implements AutoCloseable {
  private static final Logger LOG = LoggerFactory.getLogger(Reviewer.class);

  private final PreparedRecords records = new PreparedRecords();
  private final TenhouFetcher tenhou = new TenhouFetcher();
  private final ResultStore store;
  private final ModelRegistry models;
  private final AnalysisJobs analyses;
  private final ScenarioService scenarios;
  private final Operations operations;
  private final ScheduledExecutorService sweeper =
      Executors.newSingleThreadScheduledExecutor(
          Thread.ofPlatform().name("reviewer-sweep").daemon().factory());

  private Reviewer(ResultStore store, ModelCatalog catalog, ReviewerSettings settings) {
    this.store = store;
    models = new ModelRegistry(catalog, settings.server().maxOpenModels());
    analyses = new AnalysisJobs(records, models, store, settings.analysis());
    scenarios = new ScenarioService(models);
    var importer = new RecordImporter(records, tenhou);
    operations = new Operations(catalog, records, importer, analyses, store, scenarios);
    sweeper.scheduleWithFixedDelay(this::sweep, 1, 1, TimeUnit.MINUTES);
  }

  /**
   * モデルの一覧を読み、保存先を開く。モデルはまだ開かない。
   *
   * @param data 解析結果の保存先
   * @param modelsJson null ならモデルの無い一覧で始める
   * @throws ReviewerException data_locked
   * @throws SettingsException models.json の書き方が誤っている
   */
  public static Reviewer open(
      Path data, Path modelsJson, ModelFamilies families, ReviewerSettings settings)
      throws IOException {
    ModelCatalog catalog =
        modelsJson == null ? ModelCatalog.empty() : ModelCatalog.load(modelsJson, families);
    return new Reviewer(ResultStore.open(data), catalog, settings);
  }

  public Operations operations() {
    return operations;
  }

  private void sweep() {
    List<Runnable> tasks =
        List.of(records::sweep, analyses::sweep, models::sweep, scenarios::sweep, store::sweep);
    for (Runnable task : tasks)
      try {
        task.run();
      } catch (RuntimeException failure) {
        LOG.error("Could not sweep the reviewer state.", failure);
      }
  }

  /** 使う側から順に閉じる。解析は取り消して、止まるのを待つ。 */
  @Override
  public void close() {
    sweeper.close();
    analyses.close();
    models.close();
    store.close();
    tenhou.close();
  }
}
