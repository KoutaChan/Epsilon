package com.epsilon.prism.train.run;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.RunDirectory;
import com.epsilon.agent.settings.RecordFile;
import com.epsilon.base.io.AtomicFiles;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;

/**
 * 1 つの学習のディレクトリの中の置き場。
 *
 * @param directory 設定・状態・ロックなど、どのアプリでも同じ物の置き場
 */
public record TrainingRun(RunDirectory directory) {

  public TrainingRun(Path root) {
    this(new RunDirectory(root));
  }

  /** 公開した方策。番号 0 は、学ぶ前の重み。 */
  public Numbered snapshots() {
    return new Numbered(directory.snapshots());
  }

  /** 局末の状態から最終順位を見込むモデル。 */
  public Numbered ranks() {
    return new Numbered(directory.grp());
  }

  /** 続きから学ぶための、更新側の状態。 */
  public Path state() {
    return directory.root().resolve("training.bin");
  }

  /** 更新のプロセスが動いている間だけ持つロック。起動役が先に落ちても、更新が 2 つ同時には動かない。 */
  public Path lock() {
    return directory.work().resolve("trainer.lock");
  }

  /** 収集側が書いた、比較の組。 */
  public Inbox comparisons() {
    return new Inbox(directory.work().resolve("comparisons"));
  }

  /** 収集側が書いた、終わった半荘の記録。 */
  public Inbox games() {
    return new Inbox(directory.work().resolve("games"));
  }

  /** 更新側が受け取った比較の組。 */
  public Path replay() {
    return directory.work().resolve("replay");
  }

  /** ある間だけ、更新も受け持つ GPU の自己対戦を休ませる印。 */
  public Path hold() {
    return directory.work().resolve("hold");
  }

  /**
   * 収集側をこれまでに起動した回数を返し、1 回分進める。落ちても同じ数を返さないように、返す前に書き終える。
   *
   * @param collector 収集側の番号
   */
  public int starts(int collector) throws IOException {
    Path file = directory.work().resolve("collector-" + collector + ".json");
    int count = Files.exists(file) ? RecordFile.read(Starts.class, file).value().count() : 0;
    DurableFiles.writeExclusive(file, new Starts(count + 1));
    return count;
  }

  private record Starts(int count) {}

  /** 子のプロセスの記録。 */
  public Path log(String process) {
    return logs().resolve(process + ".log");
  }

  /** 子のプロセスの記録を置くディレクトリ。 */
  public Path logs() {
    return directory.root().resolve("logs");
  }

  /** 書く先を用意し、終了したプロセスが残した書きかけを片付ける。 */
  public void create() throws IOException {
    DurableFiles.createDirectories(comparisons().directory());
    DurableFiles.createDirectories(games().directory());
    DurableFiles.createDirectories(replay());
    DurableFiles.createDirectories(logs());
    comparisons().discardAbandoned();
    games().discardAbandoned();
    var files =
        Set.of(
            directory.state().getFileName().toString(),
            directory.status().getFileName().toString());
    AtomicFiles.discardAbandoned(directory.root(), files::contains);
  }
}
