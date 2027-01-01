package com.epsilon.agent.settings;

import com.epsilon.agent.settings.Schema.ChoiceCodec;
import com.epsilon.agent.settings.Schema.Codec;
import com.epsilon.agent.settings.Schema.Component;
import com.epsilon.agent.settings.Schema.MapCodec;
import com.epsilon.agent.settings.Schema.RecordCodec;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * 層を下から重ねる。テーブルはキーごとに重ね、配列と値は上の層のもので置き換える。種類を選ぶセクションは、上の層が種類のキーを違う値に
 * したら丸ごと置き換える。全体の record の型をたどって重ねるので、種類を選ぶセクションや名前をキーにしたテーブルの中でも同じように重なる。
 */
final class Merge {

  private Merge() {}

  /**
   * @param prefix 層の木が全体のどのセクションか（コマンドのセクションなら {@code train}。全体なら空）
   * @param problems 設定ファイル以外の層に秘密のキーがあれば、そのエラーをここに足す。そのキーは層から取り除く
   */
  static Node.Table layers(
      RecordCodec root, List<Layer> layers, String prefix, List<String> problems) {
    List<List<String>> secrets = Schema.secrets(root);
    Node.Table merged = new Node.Table(Map.of(), Binder.DEFAULT_ORIGIN);
    for (Layer layer : layers) {
      Node.Table tree = layer.tree();
      if (layer.source() == Layer.Source.RECORD) {
        tree = recorded(root, tree, prefix, problems);
      }
      if (layer.source() != Layer.Source.FILE) {
        for (List<String> secret : secrets) {
          Node written = Keys.find(tree, secret);
          if (written != null) {
            String path = String.join(".", secret);
            problems.add(
                "Setting "
                    + (prefix.isEmpty() ? path : prefix + "." + path)
                    + " at "
                    + written.origin()
                    + " is secret and is read only from the settings file");
            tree = Keys.remove(tree, secret);
          }
        }
      }
      merged = tables(merged, tree, root, null);
    }
    return merged;
  }

  /** 保存した行だけを先に読み替える。重ねてから除くと、同じキーを引数に書いたときまで通ってしまう。 */
  private static Node.Table recorded(
      RecordCodec record, Node.Table tree, String path, List<String> problems) {
    RetiredKeys retired = record.type().getAnnotation(RetiredKeys.class);
    if (retired != null) {
      for (String name : retired.value()) {
        tree = tree.without(name);
      }
      for (String name : retired.unsupported()) {
        Node value = tree.get(name);
        if (value != null) {
          problems.add(
              "Cannot resume this run: "
                  + Keys.join(path, name)
                  + " at "
                  + value.origin()
                  + " is no longer supported");
          tree = tree.without(name);
        }
      }
    }
    Map<String, Node> changed = null;
    for (Component component : record.components()) {
      String name = component.name();
      if (tree.get(name) instanceof Node.Table section) {
        Node.Table kept =
            switch (component.codec()) {
              case RecordCodec child -> recorded(child, section, Keys.join(path, name), problems);
              case MapCodec map when map.value() instanceof RecordCodec entry ->
                  readable(entry, section);
              default -> section;
            };
        if (kept != section) {
          if (changed == null) {
            changed = new LinkedHashMap<>(tree.entries());
          }
          changed.put(name, kept);
        }
      }
    }
    return changed == null ? tree : new Node.Table(changed, tree.origin());
  }

  /** 名前をキーにしたテーブルから、使われず、項目の record として読めない項目を除く。 */
  private static Node.Table readable(RecordCodec record, Node.Table entries) {
    UsedBy keys = record.type().getAnnotation(UsedBy.class);
    if (keys == null) {
      return entries;
    }
    Node.Table kept = entries;
    for (Map.Entry<String, Node> entry : entries.entries().entrySet()) {
      String name = entry.getKey();
      if (!used(name, entries, keys)) {
        Binder binder = new Binder(Binder.Mode.SETTINGS, Set::of);
        binder.value(record, entry.getValue(), name);
        if (!binder.problems().isEmpty()) {
          kept = kept.without(name);
        }
      }
    }
    return kept;
  }

  /** 項目を定期的に使うか、ほかの項目が名前を書いて使うか。 */
  private static boolean used(String name, Node.Table entries, UsedBy keys) {
    Node never = new Node.Numeral("0", Binder.DEFAULT_ORIGIN);
    if (!never.equals(Keys.find(entries, List.of(name, keys.interval())))) {
      return true;
    }
    Node called = new Node.Text(name, Binder.DEFAULT_ORIGIN);
    return entries.entries().keySet().stream()
        .anyMatch(other -> called.equals(Keys.find(entries, List.of(other, keys.caller()))));
  }

  /**
   * キーの既定値を、いちばん下の層として重ねる。重なるのはテーブルと種類を選ぶセクションだけで、値と配列は層の値のまま。
   *
   * @param node 層を重ねたノード。無ければ null
   * @return 既定値を重ねたノード。どちらも無ければ null
   */
  static Node withDefault(Component component, Node node) {
    Node fallback = component.fallback();
    if (fallback == null || node == null) {
      return node == null ? fallback : node;
    }
    Codec codec = component.codec();
    boolean table =
        codec instanceof RecordCodec || codec instanceof MapCodec || codec instanceof ChoiceCodec;
    return table ? node(codec, fallback, fallback, node) : node;
  }

  /**
   * 1 つのキーについて、下の層のノードに上の層のノードを重ねる。
   *
   * @param fallback キーの既定値。種類を選ぶセクションで、下の層が種類のキーを書いていないときに、下の層の種類を知るのに使う
   */
  private static Node node(Codec codec, Node fallback, Node lower, Node upper) {
    if (lower == null) {
      return upper;
    }
    return switch (codec) {
      case RecordCodec record
          when lower instanceof Node.Table below && upper instanceof Node.Table above ->
          tables(below, above, record, null);
      case MapCodec map
          when lower instanceof Node.Table below && upper instanceof Node.Table above ->
          tables(below, above, null, map.value());
      case ChoiceCodec choice -> choice(choice, fallback, lower, upper);
      default -> upper;
    };
  }

  /**
   * 2 つのテーブルをキーごとに重ねる。
   *
   * @param record テーブルが record なら、その型。キーごとの型と既定値をここから引く
   * @param values 名前をキーにしたテーブルなら、値の型
   */
  private static Node.Table tables(
      Node.Table lower, Node.Table upper, RecordCodec record, Codec values) {
    Map<String, Node> entries = new LinkedHashMap<>(lower.entries());
    upper
        .entries()
        .forEach(
            (name, node) -> {
              Component component = record == null ? null : record.component(name);
              Codec codec = component != null ? component.codec() : values;
              Node fallback = component == null ? null : component.fallback();
              entries.put(
                  name, codec == null ? node : node(codec, fallback, entries.get(name), node));
            });
    return new Node.Table(entries, upper.origin());
  }

  private static Node choice(ChoiceCodec codec, Node fallback, Node lower, Node upper) {
    Node.Table below = codec.normalize(lower);
    Node.Table above = codec.normalize(upper);
    if (below == null || above == null) {
      return upper;
    }
    Node upperKind = above.get(codec.key());
    Node lowerKind = below.get(codec.key());
    if (lowerKind == null) {
      Node.Table defaults = codec.normalize(fallback);
      lowerKind = defaults == null ? null : defaults.get(codec.key());
    }
    if (upperKind != null
        && lowerKind != null
        && !Objects.equals(ChoiceCodec.name(upperKind), ChoiceCodec.name(lowerKind))) {
      return above;
    }
    String name = ChoiceCodec.name(upperKind != null ? upperKind : lowerKind);
    return tables(below, above, name == null ? null : codec.cases().get(name), null);
  }
}
