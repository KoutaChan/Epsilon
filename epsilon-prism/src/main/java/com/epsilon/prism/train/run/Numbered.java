package com.epsilon.prism.train.run;

import com.epsilon.agent.run.DurableFiles;
import com.epsilon.agent.run.RunDirectory;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.List;
import java.util.regex.Pattern;

/** 番号の付いた公開物の並び。中身を書き終えてから番号の名前を付けるので、見えている物は全てそろっている。 */
public record Numbered(Path parent) {

  private static final Pattern PENDING = Pattern.compile("\\.\\d{5,}");

  /** 公開物の中身を、渡されたディレクトリに書く処理。 */
  @FunctionalInterface
  public interface Contents {
    void write(Path directory) throws IOException;
  }

  public Path path(int number) {
    return parent.resolve(RunDirectory.number(number));
  }

  /** 公開した番号を、小さい順に並べる。 */
  public List<Integer> numbers() throws IOException {
    return RunDirectory.numbers(parent);
  }

  /** 最も新しい番号。まだ何も無ければ −1。 */
  public int latest() throws IOException {
    List<Integer> numbers = numbers();
    return numbers.isEmpty() ? -1 : numbers.getLast();
  }

  public void publish(int number, Contents contents) throws IOException {
    Path pending = pending(number);
    DurableFiles.delete(pending);
    DurableFiles.createDirectories(pending);
    contents.write(pending);
    DurableFiles.seal(pending, path(number));
  }

  /** 書きかけと消しかけの名前。番号としては見えない。 */
  private Path pending(int number) {
    return parent.resolve("." + RunDirectory.number(number));
  }

  /** 途中で止まっても、中身の欠けた物が番号として見えないように、番号の名前を外してから消す。 */
  public void delete(int number) throws IOException {
    if (Files.notExists(path(number))) return;
    Path pending = pending(number);
    DurableFiles.delete(pending);
    Files.move(path(number), pending, StandardCopyOption.ATOMIC_MOVE);
    DurableFiles.syncDirectory(parent);
    DurableFiles.delete(pending);
  }

  /** number より新しい物と、止まったプロセスが残した書きかけと消しかけを消す。公開する側が動いていない時に呼ぶ。 */
  public void rewind(int number) throws IOException {
    for (int newer : numbers().reversed()) {
      if (newer > number) delete(newer);
    }
    if (Files.notExists(parent)) return;
    try (var listed = Files.newDirectoryStream(parent)) {
      for (Path path : listed) {
        if (PENDING.matcher(path.getFileName().toString()).matches()) DurableFiles.delete(path);
      }
    }
  }
}
