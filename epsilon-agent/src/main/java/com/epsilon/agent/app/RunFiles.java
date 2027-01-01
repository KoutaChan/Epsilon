package com.epsilon.agent.app;

import com.epsilon.agent.run.RunDirectory;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** run のディレクトリの snapshots/&lt;バージョン&gt; から、公開したバージョンを探す。 */
public final class RunFiles {

  /** 公開したバージョンを並べるディレクトリ。 */
  public static final String SNAPSHOTS = "snapshots";

  private RunFiles() {}

  /**
   * run のディレクトリの snapshots/ にあるバージョンのうち、完了マーカーのファイルまで書き終えたもので、番号がいちばん大きいものを
   * 返す。無ければ IOException を投げる。
   *
   * @param complete 書き終えたことを示すファイルの名前
   */
  public static Path latestSnapshot(Path root, String complete) throws IOException {
    Path snapshots = root.resolve(SNAPSHOTS);
    if (!Files.isDirectory(snapshots)) {
      throw new IOException("Not a run directory: " + root);
    }
    return RunDirectory.numbers(snapshots).reversed().stream()
        .map(version -> snapshots.resolve(RunDirectory.number(version)))
        .filter(path -> Files.isRegularFile(path.resolve(complete)))
        .findFirst()
        .orElseThrow(() -> new IOException("No complete snapshot in " + snapshots));
  }
}
