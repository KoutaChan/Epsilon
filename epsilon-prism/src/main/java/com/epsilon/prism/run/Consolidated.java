package com.epsilon.prism.run;

import com.epsilon.agent.run.RunDirectory;
import com.epsilon.prism.settings.ConsolidateSettings;
import com.epsilon.prism.settings.PrismSettings;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/**
 * まとめ直したネットワークの置き場（run の {@value #DIRECTORY}/&lt;バージョン&gt;）と、反復がそこから始めるかの決まり。
 *
 * <pre>
 * consolidated/&lt;バージョン&gt;/student/      まとめ直したネットワーク（そのバージョンから始める反復の θ）
 * consolidated/&lt;バージョン&gt;/report.json   たどり直したコホートごとの記録
 * consolidated/&lt;バージョン&gt;.part/         書きかけ（コホートごとの区切りと進み具合）
 * </pre>
 *
 * 反復 t がまとめ直したネットワークから始めるのは、設定のまとめ直しがバージョン t で行う決まりで（{@link ConsolidateSettings#due}）、
 * 反復が自分の番号のバージョンから始めるとき。王者へ戻した反復は、戻したバージョンのネットワークからそのまま始める。
 */
public final class Consolidated {

  /** まとめ直したネットワークを並べるディレクトリの名前（run の中）。 */
  public static final String DIRECTORY = "consolidated";

  /** まとめ直したネットワークのディレクトリの名前。 */
  public static final String STUDENT = "student";

  /** たどり直したコホートごとの記録のファイルの名前。 */
  public static final String REPORT = "report.json";

  private Consolidated() {}

  /** バージョンのまとめ直しのディレクトリ。あれば中身はそろっている。 */
  public static Path directory(RunDirectory run, int version) {
    return run.root().resolve(DIRECTORY).resolve(String.format(Locale.ROOT, "%05d", version));
  }

  /** バージョンのまとめ直しの書きかけのディレクトリ。 */
  public static Path part(RunDirectory run, int version) {
    return PrismStep.part(directory(run, version));
  }

  /** バージョンのまとめ直したネットワークのディレクトリ。 */
  public static Path student(RunDirectory run, int version) {
    return directory(run, version).resolve(STUDENT);
  }

  /**
   * 反復がまとめ直したネットワークから始めるか。
   *
   * @param settings 反復に固定した設定
   * @param iteration 反復の番号
   * @param start 反復が生徒の学習を始めるバージョン
   */
  public static boolean due(PrismSettings settings, int iteration, int start) {
    return start == iteration && settings.fit().consolidate().due(iteration);
  }

  /**
   * 反復の生徒の始めのネットワークのディレクトリを返す。まとめ直したネットワークから始める反復ではそのネットワーク、ほかの反復では
   * 始めのバージョンの {@code learnFrom} のネットワーク。
   *
   * @throws IllegalStateException まとめ直したネットワークから始める反復で、そのネットワークがまだ無いとき
   */
  public static Path start(RunDirectory run, PrismSettings settings, int iteration, int start) {
    if (!due(settings, iteration, start)) {
      return Snapshot.net(run.snapshot(start), settings.memory().learnFrom());
    }
    Path student = student(run, start);
    if (!Files.isDirectory(student)) {
      throw new IllegalStateException(
          "Iteration "
              + iteration
              + " learns from the consolidated network, but "
              + student
              + " does not exist: run consolidate on this run first");
    }
    return student;
  }
}
