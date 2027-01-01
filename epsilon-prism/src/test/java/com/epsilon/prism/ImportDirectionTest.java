package com.epsilon.prism;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Pattern;
import javax.xml.parsers.DocumentBuilderFactory;
import org.testng.annotations.Test;
import org.w3c.dom.Element;

/** 本体のパッケージが直接参照してよい相手を調べる。 */
public class ImportDirectionTest {

  private static final Path MAIN = Path.of("src/main/java/com/epsilon/prism");
  private static final Path TEST = Path.of("src/test/java/com/epsilon/prism");
  private static final Pattern PACKAGE =
      Pattern.compile("(?m)^package com\\.epsilon\\.prism(?:\\.(\\w+)(?:\\.\\w+)*)?;");
  private static final Pattern REFERENCE = Pattern.compile("\\bcom\\.epsilon\\.prism\\.(\\w+)");
  private static final Pattern TRAINING_REFERENCE =
      Pattern.compile("\\bcom\\.epsilon\\.prism\\.train\\.(\\w+)");
  private static final Pattern FORBIDDEN_IMPORT =
      Pattern.compile(
          "(?m)^\\s*import\\s+(?:static\\s+)?(?:com\\.epsilon\\.classic\\..*|.*\\.\\*;)");

  /** ルートにあるクラスは個別に扱う。Main だけがコマンドを呼び出す。 */
  private static final Map<String, Set<String>> ALLOWED =
      Map.ofEntries(
          Map.entry("Main", Set.of("app")),
          Map.entry("Limits", Set.of()),
          Map.entry("Resources", Set.of()),
          Map.entry("input", Set.of("Limits")),
          Map.entry("core", Set.of("input")),
          Map.entry("model", Set.of("Limits", "input")),
          Map.entry("inference", Set.of("Resources", "core", "input", "kernel", "model")),
          Map.entry("play", Set.of("inference", "model")),
          Map.entry("eval", Set.of("Resources", "play")),
          Map.entry(
              "train",
              Set.of(
                  "Limits", "Resources", "input", "core", "kernel", "model", "inference", "play")),
          Map.entry("app", Set.of("Resources", "play", "eval", "train")));

  /** 学習の中のパッケージが参照してよい、学習のほかのパッケージ。直下のクラスは、どれも参照してよい。 */
  private static final Map<String, Set<String>> TRAINING =
      Map.of(
          "run", Set.of(),
          "compare", Set.of("run"),
          "rank", Set.of("run"),
          "replay", Set.of("compare", "run"),
          "collect", Set.of("compare", "rank", "run"),
          "learn", Set.of("compare", "run"));

  @Test
  public void productionPackagesOnlyReferToTheirDependencies() throws IOException {
    List<String> violations = new ArrayList<>();
    for (Path file : sources(MAIN)) {
      String source = Files.readString(file);
      var declaration = PACKAGE.matcher(source);
      assertTrue(declaration.find(), file.toString());
      String owner = declaration.group(1);
      if (owner == null) owner = file.getFileName().toString().replace(".java", "");
      assertTrue(ALLOWED.containsKey(owner), "Unknown package or class in " + file);
      var reference = REFERENCE.matcher(source);
      while (reference.find()) {
        String target = reference.group(1);
        if (!target.equals(owner) && !ALLOWED.get(owner).contains(target)) {
          violations.add(file + " refers to " + reference.group());
        }
      }
    }
    assertEquals(String.join("\n", violations), "");
  }

  @Test
  public void trainingPackagesOnlyReferToTheirDependencies() throws IOException {
    List<String> violations = new ArrayList<>();
    for (Path file : sources(MAIN.resolve("train"))) {
      String owner = file.getParent().getFileName().toString();
      if (owner.equals("train")) continue;
      assertTrue(TRAINING.containsKey(owner), "Unknown package of " + file);
      var reference = TRAINING_REFERENCE.matcher(Files.readString(file));
      while (reference.find()) {
        String target = reference.group(1);
        if (!target.equals(owner) && !TRAINING.get(owner).contains(target)) {
          violations.add(file + " refers to " + reference.group());
        }
      }
    }
    assertEquals(String.join("\n", violations), "");
  }

  @Test
  public void importsExcludeClassicAndWildcards() throws IOException {
    List<String> violations = new ArrayList<>();
    for (Path root : List.of(MAIN, TEST)) {
      for (Path file : sources(root)) {
        var matcher = FORBIDDEN_IMPORT.matcher(Files.readString(file));
        while (matcher.find()) violations.add(file + " " + matcher.group().strip());
      }
    }
    assertEquals(String.join("\n", violations), "");
  }

  @Test
  public void classicIsOnlyARuntimeDependency() throws Exception {
    var parser = DocumentBuilderFactory.newInstance().newDocumentBuilder();
    var dependencies = parser.parse(Path.of("pom.xml").toFile()).getElementsByTagName("dependency");
    for (int i = 0; i < dependencies.getLength(); i++) {
      var dependency = (Element) dependencies.item(i);
      String name = dependency.getElementsByTagName("artifactId").item(0).getTextContent().trim();
      if (!name.equals("epsilon-classic")) continue;
      var scopes = dependency.getElementsByTagName("scope");
      assertEquals(scopes.getLength(), 1);
      assertEquals(scopes.item(0).getTextContent().trim(), "runtime");
    }
  }

  private static List<Path> sources(Path root) throws IOException {
    try (var paths = Files.walk(root)) {
      return paths.filter(path -> path.toString().endsWith(".java")).sorted().toList();
    }
  }
}
