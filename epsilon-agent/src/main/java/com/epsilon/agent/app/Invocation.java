package com.epsilon.agent.app;

import com.epsilon.agent.settings.KeyInfo;
import com.epsilon.agent.settings.Layer;
import com.epsilon.agent.settings.Node;
import com.epsilon.agent.settings.Settings;
import com.epsilon.agent.settings.SettingsException;
import com.epsilon.agent.settings.Toml;
import java.lang.reflect.ParameterizedType;
import java.lang.reflect.Type;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 読んだコマンドライン。形は {@code <コマンド> [--名前 値 …]}。{@code --settings FILE}、{@code --preset 名前}（くり返せる）、
 * {@code --set パス=値}（くり返せる）は、どこに書いてもよい。値は省けない（真偽値も {@code --replace true} と書く）。
 *
 * <p>書き間違えると、秘密の値が独立した語になることがある。ログとエラーメッセージには宣言された名前と公開の値だけを書き、ほかの語は
 * 位置で示す。位置は、プログラムに渡された語を 1 から数えたもの。
 *
 * @param words {@code --} で始まらない語。コマンドの名前と、{@code help} の後に続くコマンドの名前
 * @param positions words の語の位置。words と同じ順
 * @param settings {@code --settings} のファイル。無ければ null
 * @param presets {@code --preset} の名前。書いた順
 * @param sets {@code --set} の「パス=値」。書いた順
 * @param arguments コマンドの引数。書いた順
 */
record Invocation(
    List<String> words,
    List<Integer> positions,
    Path settings,
    List<String> presets,
    List<String> sets,
    List<Argument> arguments) {

  /** 伏せた値の代わりに書く文字列。 */
  static final String MASK = "********";

  /** コマンドの引数から作る層の出どころ。 */
  static final String ORIGIN = "command line";

  /**
   * @param name {@code --} を除いた名前
   * @param position 名前の位置
   */
  record Argument(String name, String value, int position) {}

  Invocation {
    words = List.copyOf(words);
    positions = List.copyOf(positions);
    presets = List.copyOf(presets);
    sets = List.copyOf(sets);
    arguments = List.copyOf(arguments);
  }

  /**
   * コマンドラインを読む。
   *
   * @param catalog 宣言された引数の名前を調べる、コマンドの一覧
   * @throws SettingsException 値の無い {@code --名前} があるか、{@code --settings} が 2 回ある
   */
  static Invocation parse(String[] args, Catalog catalog) {
    List<String> words = new ArrayList<>();
    List<Integer> positions = new ArrayList<>();
    List<String> presets = new ArrayList<>();
    List<String> sets = new ArrayList<>();
    List<Argument> arguments = new ArrayList<>();
    List<String> problems = new ArrayList<>();
    Path settings = null;
    for (int index = 0; index < args.length; index++) {
      String token = args[index];
      int position = index + 1;
      if (token.contains("=")) {
        problems.add(unexpected(position));
        continue;
      }
      if (!token.startsWith("--")) {
        words.add(token);
        positions.add(position);
        continue;
      }
      String name = token.substring(2);
      if (index + 1 >= args.length || args[index + 1].startsWith("--")) {
        String argument = catalog.declares(name) ? token : "at position " + position;
        problems.add("Argument " + argument + " needs a value");
        continue;
      }
      String value = args[++index];
      switch (name) {
        case "settings" -> {
          if (settings != null) {
            problems.add("Argument --settings is given twice");
          }
          settings = Path.of(value);
        }
        case "preset" -> presets.add(value);
        case "set" -> sets.add(value);
        default -> arguments.add(new Argument(name, value, position));
      }
    }
    if (!problems.isEmpty()) {
      throw new SettingsException(problems);
    }
    return new Invocation(words, positions, settings, presets, sets, arguments);
  }

  private static String unexpected(int position) {
    return "Unexpected argument at position " + position + " (use --name value)";
  }

  /** {@code --settings}・{@code --preset}・{@code --set} のどれかを受けたか。 */
  boolean hasLayers() {
    return settings != null || !presets.isEmpty() || !sets.isEmpty();
  }

  /**
   * コマンドの record を作る。引数をコマンドのセクションの層にして、渡した層の上に重ね、record にバインドする。
   *
   * @param match 選んだコマンドと、名前に使った語の数
   * @param layers 下から順に並べた層。引数の層はこの上に重ねる
   * @throws SettingsException 知らない引数、くり返せない引数の 2 回目、余った語、バインドの誤りのどれかがある
   */
  Record command(Catalog.Match match, List<Layer> layers) {
    Catalog.Entry entry = match.entry();
    List<String> problems = new ArrayList<>();
    List<Argument> given = new ArrayList<>(arguments);
    int used = match.words();
    if (entry.type() == Help.class && words.size() > used) {
      String command = String.join(" ", words.subList(used, words.size()));
      given.add(new Argument("command", command, positions.get(used)));
    } else {
      positions.subList(used, positions.size()).forEach(extra -> problems.add(unexpected(extra)));
    }
    Map<List<String>, Node> values = new LinkedHashMap<>();
    Map<List<String>, List<Node>> repeated = new LinkedHashMap<>();
    for (Argument argument : given) {
      Catalog.Parameter parameter = entry.arguments().get(argument.name());
      if (parameter == null) {
        problems.add(
            "Unknown argument at position "
                + argument.position()
                + " for "
                + entry.name()
                + Catalog.suggestion(
                    argument.name(), entry.arguments().keySet(), " (did you mean --", "?)"));
        continue;
      }
      String origin = "--" + argument.name();
      Type type = parameter.component().getGenericType();
      Type element = element(type);
      try {
        if (element != null) {
          repeated
              .computeIfAbsent(parameter.path(), path -> new ArrayList<>())
              .add(node(element, argument.value(), origin));
        } else if (values.putIfAbsent(parameter.path(), node(type, argument.value(), origin))
            != null) {
          problems.add("Argument --" + argument.name() + " is given twice");
        }
      } catch (SettingsException unreadable) {
        problems.addAll(unreadable.problems());
      }
    }
    repeated.forEach(
        (path, items) ->
            values.put(
                path, new Node.Array(items, "--" + Catalog.argument(String.join(".", path)))));
    if (!problems.isEmpty()) {
      throw new SettingsException(problems);
    }
    Node.Table section = table(values);
    List<String> path = entry.words();
    for (int index = path.size() - 1; index >= 0; index--) {
      section = new Node.Table(Map.of(path.get(index), section), ORIGIN);
    }
    List<Layer> stacked = new ArrayList<>(layers);
    stacked.add(new Layer(ORIGIN, Layer.Source.COMMAND_LINE, section, List.of()));
    try {
      return Settings.section(entry.type(), entry.section(), stacked).value();
    } catch (SettingsException invalid) {
      throw new SettingsException(arguments(entry, invalid.problems()));
    }
  }

  /** 始めのログには、全体の設定と選んだコマンドで秘密を含まないと分かる値だけを書く。 */
  String describe(Catalog.Entry entry, Class<? extends Record> schema) {
    Set<String> visible = visibleKeys(schema, "");
    Set<String> command = visibleKeys(entry.type(), entry.section() + ".");
    if (entry.type() == SettingsChange.class) {
      command.remove(entry.section() + ".change");
    }
    StringBuilder out = new StringBuilder(entry.name());
    for (Argument argument : arguments) {
      Catalog.Parameter parameter = entry.arguments().get(argument.name());
      out.append(" --").append(parameter == null ? MASK : argument.name()).append(' ');
      if (entry.type() == SettingsChange.class && argument.name().equals("change")) {
        out.append(describeAssignment(argument.value(), visible));
      } else {
        boolean known =
            parameter != null
                && command.contains(entry.section() + "." + String.join(".", parameter.path()));
        out.append(known ? argument.value() : MASK);
      }
    }
    if (settings != null) {
      out.append(" --settings ").append(settings);
    }
    presets.forEach(preset -> out.append(" --preset ").append(preset));
    visible.addAll(command);
    for (String set : sets) {
      out.append(" --set ").append(describeAssignment(set, visible));
    }
    return out.toString();
  }

  private static Set<String> visibleKeys(Class<? extends Record> type, String prefix) {
    List<KeyInfo> keys = Settings.describe(type);
    Set<String> visible = new HashSet<>();
    for (KeyInfo key : keys) {
      visible.add(prefix + key.path());
    }
    for (KeyInfo key : keys) {
      if (key.secret()) {
        String path = prefix + key.path();
        visible.removeIf(name -> name.equals(path) || path.startsWith(name + "."));
      }
    }
    return visible;
  }

  private static String describeAssignment(String text, Set<String> visible) {
    try {
      Toml.Assignment assignment = Toml.assignment(text, ORIGIN);
      String path = assignment.path();
      Node value = assignment.value();
      boolean show = visible.contains(path) && !containsTable(value);
      return path + "=" + (show ? Toml.inline(value) : MASK);
    } catch (SettingsException unreadable) {
      return MASK;
    }
  }

  /** インラインテーブルには、キーの一覧に無い子も書ける。 */
  private static boolean containsTable(Node node) {
    return node instanceof Node.Table
        || node instanceof Node.Array array
            && array.items().stream().anyMatch(Invocation::containsTable);
  }

  /** キーのパスごとの値から、入れ子の表を作る。 */
  private static Node.Table table(Map<List<String>, Node> values) {
    Map<String, Node> entries = new LinkedHashMap<>();
    Map<String, Map<List<String>, Node>> nested = new LinkedHashMap<>();
    values.forEach(
        (path, value) -> {
          if (path.size() == 1) {
            entries.put(path.getFirst(), value);
          } else {
            nested
                .computeIfAbsent(path.getFirst(), name -> new LinkedHashMap<>())
                .put(path.subList(1, path.size()), value);
          }
        });
    nested.forEach((name, children) -> entries.put(name, table(children)));
    return new Node.Table(entries, ORIGIN);
  }

  /** List か Set の型なら、要素の型を返す。ほかの型では null。 */
  private static Type element(Type type) {
    if (type instanceof ParameterizedType parameterized) {
      Type raw = parameterized.getRawType();
      if (raw == List.class || raw == Set.class) {
        return parameterized.getActualTypeArguments()[0];
      }
    }
    return null;
  }

  /** 文字列とパスの値はそのまま使い、ほかの型の値は TOML の値として読む。 */
  private static Node node(Type type, String value, String origin) {
    if (type == String.class || type == Path.class) {
      return new Node.Text(value, origin);
    }
    return Toml.value(value, origin);
  }

  /**
   * バインドのエラーメッセージで、コマンドのセクションのキーのパスを引数の名前に直す（{@code Missing setting train.run} なら
   * {@code Missing argument --run}）。
   */
  private static List<String> arguments(Catalog.Entry entry, List<String> problems) {
    Pattern key =
        Pattern.compile(
            "(Missing|Invalid) setting " + Pattern.quote(entry.section() + ".") + "([\\w.]+)");
    List<String> rewritten = new ArrayList<>(problems.size());
    for (String problem : problems) {
      Matcher matcher = key.matcher(problem);
      rewritten.add(
          matcher.lookingAt()
              ? matcher.group(1)
                  + " argument --"
                  + Catalog.argument(matcher.group(2))
                  + problem.substring(matcher.end())
              : problem);
    }
    return rewritten;
  }
}
