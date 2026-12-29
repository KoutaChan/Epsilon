package com.epsilon.reviewer;

import com.epsilon.mahjong.ModuleDependencies;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.testng.Assert;
import org.testng.annotations.Test;

/**
 * import の向きを確かめる。Reviewer の本体は PRISM と classic のパッケージを import しない（モデルは実行時に ServiceLoader で見つける）。
 * テストが import してよいのは、乱数の重みでチェックポイントを書いて開くためのクラスだけ。ワイルドカードの import は、本体でもテストでも認めない。
 * 本体のパッケージどうしは、{@link #LAYERS} の下の層だけを import する。
 */
public class ImportDirectionTest {
  private static final Pattern MODEL_MODULES =
      Pattern.compile("com\\.epsilon\\.(prism|prism4p|prism3p|classic)\\..*");

  /** テストが import してよい、チェックポイント用のヘルパー。 */
  private static final Set<String> TEST_HELPERS =
      Set.of(
          "com.epsilon.classic.RandomCheckpoints",
          "com.epsilon.classic.Architecture",
          "com.epsilon.classic.ClassicFamily",
          "com.epsilon.prism.input.InputFormat",
          "com.epsilon.prism.model.PrismNetwork",
          "com.epsilon.prism.model.PrismShape",
          "com.epsilon.prism.policy.PolicyParams",
          "com.epsilon.prism.run.Snapshot");

  /**
   * 本体のパッケージの層。下の層から順に並べる。パッケージが import してよいのは、自分より下の層のパッケージだけで、同じ層のパッケージも
   * import しない。空の名前は先頭のパッケージ（入口の Main と StdioMain）を表す。
   */
  private static final List<Set<String>> LAYERS =
      List.of(
          Set.of("error"),
          Set.of("id", "json", "view"),
          Set.of("review"),
          Set.of("document"),
          Set.of("model", "store"),
          Set.of("record"),
          Set.of("analysis", "scenario"),
          Set.of("api"),
          Set.of("http", "stdio"),
          Set.of(""));

  /** Reviewer の本体のクラスの import。グループ 1 は先頭の下のパッケージの名前で、先頭のパッケージのクラスなら null。 */
  private static final Pattern REVIEWER_IMPORT =
      Pattern.compile("import (?:static )?com\\.epsilon\\.reviewer\\.(?:([a-z]\\w*)\\.)?[A-Z].*;");

  @Test
  public void mainImportsNoModelModule() throws IOException {
    ModuleDependencies.checkImports(Path.of("src/main/java"), MODEL_MODULES.asMatchPredicate());
  }

  @Test
  public void testsImportOnlyTheCheckpointHelpers() throws IOException {
    ModuleDependencies.checkImports(
        Path.of("src/test/java"),
        name -> MODEL_MODULES.matcher(name).matches() && !TEST_HELPERS.contains(name));
  }

  @Test
  public void mainPackagesImportOnlyLowerLayers() throws IOException {
    Path root = Path.of("src/main/java/com/epsilon/reviewer");
    List<String> violations = new ArrayList<>();
    try (Stream<Path> files = Files.walk(root)) {
      for (Path file : files.filter(path -> path.toString().endsWith(".java")).toList()) {
        Path folder = root.relativize(file.getParent());
        String own = folder.getName(0).toString();
        for (String line : Files.readAllLines(file)) {
          Matcher imported = REVIEWER_IMPORT.matcher(line);
          if (!imported.matches()) continue;
          String target = imported.group(1) == null ? "" : imported.group(1);
          if (!target.equals(own) && layer(target) >= layer(own))
            violations.add(root.relativize(file) + ": " + line);
        }
      }
    }
    Assert.assertEquals(violations, List.of());
  }

  /** パッケージの層の番号（下の層ほど小さい）。{@link #LAYERS} に無いパッケージなら AssertionError を投げる。 */
  private static int layer(String name) {
    for (int layer = 0; layer < LAYERS.size(); layer++)
      if (LAYERS.get(layer).contains(name)) return layer;
    throw new AssertionError("The package " + name + " has no layer.");
  }
}
