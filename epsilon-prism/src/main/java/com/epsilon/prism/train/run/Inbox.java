package com.epsilon.prism.train.run;

import com.epsilon.base.io.AtomicFiles;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

/** 収集側が書き、更新側が受け取るファイルの置き場。名前の時刻は、書き終えた順とは限らない。 */
public record Inbox(Path directory) {

  private static final String SUFFIX = ".bin";
  private static final Pattern NAME = Pattern.compile("\\d{13}-\\d+-\\d+-\\d+\\.bin");

  /**
   * 今の時刻から決まる、新しいファイルの名前。時計が戻っても、前に書いた名前とは重ならない。
   *
   * @param collector 収集側の番号
   * @param starts その収集側を前に起動した回数
   * @param sequence 起動してから書いた順の番号
   */
  public Path next(int collector, int starts, long sequence) {
    long now = System.currentTimeMillis();
    return directory.resolve(
        String.format(Locale.ROOT, "%013d-%d-%d-%d%s", now, collector, starts, sequence, SUFFIX));
  }

  /** 終了した収集側の書きかけだけを消す。 */
  void discardAbandoned() throws IOException {
    AtomicFiles.discardAbandoned(directory, NAME.asMatchPredicate());
  }

  /** 書き終わっているファイルを、名前の順に並べる。 */
  public List<Path> arrived() throws IOException {
    if (Files.notExists(directory)) return List.of();
    try (var paths = Files.list(directory)) {
      return paths.filter(path -> path.toString().endsWith(SUFFIX)).sorted().toList();
    }
  }
}
