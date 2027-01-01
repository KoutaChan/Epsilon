package com.epsilon.prism.input;

import com.epsilon.agent.observe.codec.SchemaDigest;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.rules.VariantScoped;
import com.epsilon.mahjong.rules.Vocabulary;
import com.epsilon.prism.Limits;
import com.epsilon.prism.input.CandidateCodes.Slot;
import com.epsilon.prism.input.EventTable.PublicEvent;
import com.epsilon.prism.input.FieldSpec.BoundedField;
import com.epsilon.prism.input.InputBlob.ActionColumn;
import com.epsilon.prism.input.InputBlob.RowColumn;
import com.epsilon.prism.input.InputBlob.Tensor;
import com.epsilon.prism.input.InputSchema.ActionRole;
import com.epsilon.prism.input.InputSchema.CategoryField;
import com.epsilon.prism.input.InputSchema.DiscardExact;
import com.epsilon.prism.input.InputSchema.EventField;
import com.epsilon.prism.input.InputSchema.EventScalar;
import com.epsilon.prism.input.InputSchema.ExactField;
import com.epsilon.prism.input.InputSchema.KeyBlock;
import com.epsilon.prism.input.InputSchema.RelationAttribute;
import com.epsilon.prism.input.InputSchema.RiichiExact;
import com.epsilon.prism.input.InputSchema.RoundField;
import com.epsilon.prism.input.InputSchema.RoundScalar;
import com.epsilon.prism.input.InputSchema.ScalarField;
import com.epsilon.prism.input.InputSchema.SeatField;
import com.epsilon.prism.input.InputSchema.SeatScalar;
import com.epsilon.prism.input.InputSchema.TileField;
import com.epsilon.prism.input.InputSchema.TileKeys;
import com.epsilon.prism.input.InputSchema.TransitionField;
import com.epsilon.prism.input.InputSchema.TransitionScalar;
import com.epsilon.prism.input.InputSchema.WaitClass;
import com.epsilon.prism.input.InputSchema.WinExact;
import com.epsilon.prism.input.SuitCanonicalizer.SuitKey;
import com.epsilon.prism.input.TileSafety.Safety;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 1 つのルールと入力の世代の、入力の形式。トークンの列、遷移のコード、テンソルの幅を決める。
 *
 * <p>同じルールと世代にはいつも同じインスタンスを返すので、形式は {@code ==} で比べてよい。
 */
public final class InputFormat {

  private record Key(Variant variant, InputGeneration generation) {}

  private static final Map<Key, InputFormat> FORMATS = new ConcurrentHashMap<>();

  /**
   * {@link #publishedDescription} の記述で、{@code InputSchema$型名} の形で書く型。
   */
  private static final Set<Class<?>> NESTED_NAMES =
      Set.of(
          Tensor.class,
          RowColumn.class,
          ActionColumn.class,
          PublicEvent.class,
          Safety.class,
          SuitKey.class,
          PassGrade.class);

  private final Variant variant;
  private final InputGeneration generation;
  private final Vocabulary<ActionRole> roles;
  private final Vocabulary<WinExact> winFields;
  private final TokenLayout<RoundField> round;
  private final TokenLayout<SeatField> seat;
  private final TokenLayout<TileField> tile;
  private final TokenLayout<EventField> event;
  private final TokenLayout<TransitionField> transition;
  private final TokenLayout<RelationAttribute> relation;
  private final TileRelations tileRelations;
  private final KeyRange[] blocks = new KeyRange[KeyBlock.values().length];
  private final Keys keys;
  private final TileKeyCode tileCode;
  private final CandidateCodes candidateCodes;
  private final String description;
  private final String fingerprint;

  /** ルールと入力の世代から、入力の形式を返す。 */
  public static InputFormat of(Variant variant, InputGeneration generation) {
    return FORMATS.computeIfAbsent(new Key(variant, generation), InputFormat::new);
  }

  private InputFormat(Key key) {
    variant = key.variant();
    generation = key.generation();
    roles = Vocabulary.of(ActionRole.class, variant);
    winFields = Vocabulary.of(WinExact.class, variant);
    round = TokenLayout.of(RoundField.class, variant, generation);
    seat = TokenLayout.of(SeatField.class, variant, generation);
    tile = TokenLayout.of(TileField.class, variant, generation);
    event = TokenLayout.of(EventField.class, variant, generation);
    transition = TokenLayout.of(TransitionField.class, variant, generation);
    relation = TokenLayout.of(RelationAttribute.class, variant, generation);
    tileRelations =
        switch (generation) {
          case V2 -> TileRelations.STANDARD;
          case V4 -> TileRelations.CROSS_SUIT_RANK_DELTA;
        };
    int firstKey = 0;
    int firstCode = 0;
    for (KeyBlock block : KeyBlock.values()) {
      var range = new KeyRange(firstKey, firstCode, block.keys(variant), block.codes(variant));
      blocks[block.ordinal()] = range;
      firstKey += range.keys();
      firstCode += range.codes();
    }
    if (firstCode > FieldSpec.MAX_VOCABULARY) {
      throw new IllegalStateException("Key codes exceed u8: " + firstCode);
    }
    keys =
        new Keys(
            block(KeyBlock.ROUND).keys(),
            block(KeyBlock.SEAT).keys(),
            block(KeyBlock.TILE).keys(),
            firstCode);
    tileCode = new TileKeyCode(block(KeyBlock.TILE).firstCode(), TileKeys.SPACE);
    candidateCodes = new CandidateCodes(this);
    SchemaDigest digest = digest();
    description = digest.toString();
    fingerprint = digest.hex();
  }

  public Variant variant() {
    return variant;
  }

  public InputGeneration generation() {
    return generation;
  }

  /** 同じ牌の手出しとツモ切りを、別の遷移を持つ別の手として扱うなら true。 */
  public boolean separateDiscards() {
    return generation == InputGeneration.V4;
  }

  /** 列・語彙・並びを決める記述の、短いハッシュ。保存したモデルと照合する。 */
  public String fingerprint() {
    return fingerprint;
  }

  /** フィンガープリントの元にする記述。 */
  String description() {
    return description;
  }

  public TokenLayout<RoundField> round() {
    return round;
  }

  public TokenLayout<SeatField> seat() {
    return seat;
  }

  public TokenLayout<TileField> tile() {
    return tile;
  }

  public TokenLayout<EventField> event() {
    return event;
  }

  public TokenLayout<TransitionField> transition() {
    return transition;
  }

  public TokenLayout<RelationAttribute> relation() {
    return relation;
  }

  /** 牌のトークンどうしの関係の集合。 */
  public TileRelations tileRelations() {
    return tileRelations;
  }

  /** 牌のトークンの組ごとの、関係の種類の番号。添字は「クエリ × トークンの数 ＋ キー」。 */
  public int[] tileRelationTable() {
    return tileRelations.table(tileTokens());
  }

  public CandidateCodes candidateCodes() {
    return candidateCodes;
  }

  /** 入力の領域の、軸の要素 1 つあたりの列の数。 */
  public int width(Tensor tensor) {
    return switch (tensor) {
      case ROUND_CATEGORY -> round.width();
      case ROUND_SCALAR -> RoundScalar.values().length;
      case SEAT_CATEGORY -> seat.width();
      case SEAT_SCALAR -> SeatScalar.values().length;
      case TILE_CATEGORY -> tile.width();
      case EVENT_CATEGORY -> event.width();
      case EVENT_SCALAR -> EventScalar.values().length;
      case RELATION -> relation.width();
      case TRANSITION_CATEGORY -> transition.width();
      case TRANSITION_SCALAR -> TransitionScalar.values().length;
      case TRANSITION_CODE -> candidateCodes.codeWidth();
      case DISCARD_EXACT -> DiscardExact.values().length;
      case ACTION_COLUMN -> ActionColumn.values().length;
      case ACTION_EXACT -> Math.max(winFields.size(), RiichiExact.values().length);
      case ROW_COLUMN -> RowColumn.values().length;
    };
  }

  /** このルールにある、手の扱い。番号は {@link ActionColumn#ROLE} に書く値になる。 */
  public List<ActionRole> roles() {
    return roles.constants();
  }

  int roleIndex(ActionRole role) {
    return roles.index(role);
  }

  /** このルールの、和了の手の厳密なフィールド。 */
  public Vocabulary<WinExact> winFields() {
    return winFields;
  }

  /** 行ごとの席のトークンの数。 */
  public int seats() {
    return keys.seat();
  }

  /** 行ごとの牌のトークンの数。 */
  public int tiles() {
    return keys.tile();
  }

  /** 行ごとに必ずあるトークン（局・席・牌）の数。 */
  public int fixedTokens() {
    return keys.count();
  }

  /** 行ごとのイベントのトークンの上限。公開のイベントの上限に、槓ドラの表示牌の数を足す。 */
  public int maxEvents() {
    return variant.maxPublicEvents() + Limits.MAX_INDICATORS - 1;
  }

  /** 牌のトークンの並び。 */
  public TileTokens tileTokens() {
    return TileTokens.of(variant);
  }

  public Keys keys() {
    return keys;
  }

  public KeyRange block(KeyBlock block) {
    return blocks[block.ordinal()];
  }

  public TileKeyCode tileKeyCode() {
    return tileCode;
  }

  int seatCode(int seat, boolean involved) {
    return block(KeyBlock.SEAT).firstCode()
        + Objects.checkIndex(seat, variant.seats()) * 2
        + (involved ? 1 : 0);
  }

  int tileCode(int count, boolean ukeire, WaitClass wait, boolean discarded) {
    return tileCode.encode(count, ukeire, wait == null ? 0 : wait.ordinal() + 1, discarded);
  }

  @Override
  public String toString() {
    return variant + " " + generation + " input " + fingerprint;
  }

  /**
   * 配布済みの四人打ちの V2 と同じ記述を作るなら true。その記述は、牌の並び・並べ替える色・効用の値を省く。
   */
  private boolean publishedDescription() {
    return variant == Variant.TENHOU_4P && generation == InputGeneration.V2;
  }

  private SchemaDigest digest() {
    SchemaDigest digest =
        SchemaDigest.named(
            switch (variant) {
              case TENHOU_4P -> "epsilon-prism-v2-input";
              case TENHOU_3P -> "epsilon-prism-3p-input";
            });
    Map<Class<?>, Vocabulary<?>> valueTypes = new LinkedHashMap<>();
    for (Class<?> type : SchemaDigest.sorted(CategoryField.class.getPermittedSubclasses())) {
      appendBounded(digest, type, valueTypes);
    }
    appendBounded(digest, RelationAttribute.class, valueTypes);
    valueTypes.values().forEach(vocabulary -> values(digest, vocabulary));
    for (Class<?> type : SchemaDigest.sorted(ScalarField.class.getPermittedSubclasses())) {
      StringBuilder scalars = new StringBuilder();
      for (Object constant : constants(type)) {
        float scale = ((ScalarField) constant).scale(variant);
        scalars.append(constant).append('/').append(scale).append(',');
      }
      digest.with(SchemaDigest.name(type), scalars);
    }
    for (Class<?> type : SchemaDigest.sorted(ExactField.class.getPermittedSubclasses())) {
      StringBuilder exact = new StringBuilder();
      for (Object constant : constants(type)) {
        exact.append(constant).append('/').append(((ExactField) constant).scale()).append(',');
      }
      digest.with(SchemaDigest.name(type), exact);
    }
    digest
        .values(Vocabulary.of(WaitClass.class, variant))
        .values(Vocabulary.of(ActionRole.class, variant));
    values(digest, Vocabulary.of(ActionColumn.class, variant));
    values(digest, Vocabulary.of(RowColumn.class, variant));
    values(digest, Vocabulary.of(SuitKey.class, variant));
    StringBuilder roles = new StringBuilder();
    for (Action.Type type : Vocabulary.of(Action.Type.class, variant).constants()) {
      roles.append(type).append('>').append(ActionRole.of(type)).append(',');
    }
    StringBuilder gates = new StringBuilder();
    for (ActionRole role : roles()) {
      gates.append(role).append('=').append(role.gate()).append(',');
    }
    StringBuilder tensors = new StringBuilder();
    for (Tensor tensor : Tensor.values()) {
      tensors.append(tensor).append(':').append(tensor.axis()).append(':');
      tensors.append(tensor.element()).append(',');
    }
    StringBuilder grades = new StringBuilder();
    for (PassGrade grade : PassGrade.values()) {
      grades.append(grade).append('=');
      if (grade.scored()) {
        grades.append(grade.basePoints());
      } else {
        grades.append('-');
      }
      grades.append(',');
    }
    StringBuilder blocks = new StringBuilder();
    for (KeyBlock block : KeyBlock.values()) {
      blocks.append(block).append('=').append(block(block).keys()).append('x');
      blocks.append(block(block).codes()).append(',');
    }
    digest
        .with("roles", roles)
        .with("gates", gates)
        .with(name(Tensor.class), tensors)
        .with(name(PassGrade.class), grades)
        .with(SchemaDigest.name(KeyBlock.class), blocks);
    StringBuilder ranks = new StringBuilder(generation.utility.name());
    if (!publishedDescription()) {
      StringBuilder tiles = new StringBuilder();
      TileTokens tokens = tileTokens();
      for (int t = 0; t < tokens.count(); t++) tiles.append(tokens.kind(t)).append(',');
      digest.with("tiles", tiles).with("movableSuits", tokens.movableSuits());
      for (int rank = 0; rank < variant.seats(); rank++) {
        ranks.append(rank == 0 ? '=' : ',').append(generation.utility.value(variant, rank));
      }
    }
    digest
        .with("events", InputSchema.eventCapacity(variant))
        .with("actions", Limits.MAX_LEGAL_ACTIONS)
        .with("transitions", Limits.MAX_TRANSITIONS)
        .with("alignment", BatchPlan.TENSOR_ALIGNMENT)
        .with("utility", ranks);
    if (generation == InputGeneration.V4) {
      digest.with("generation", generation).with("tileRelations", tileRelations.describe());
      for (Slot slot : candidateCodes.slots()) {
        digest.with(
            slot.parameter(),
            slot.column() + "/" + slot.firstRow() + "/" + slot.space().describe());
      }
    }
    return digest;
  }

  /** このルールにある定数を、宣言の順に返す。 */
  private List<?> constants(Class<?> type) {
    return List.of(type.getEnumConstants()).stream()
        .filter(constant -> !(constant instanceof VariantScoped scoped) || scoped.in(variant))
        .toList();
  }

  private String name(Class<?> type) {
    return publishedDescription() && NESTED_NAMES.contains(type)
        ? "InputSchema$" + type.getSimpleName()
        : SchemaDigest.name(type);
  }

  /** 語彙の型の名前と値の並びを書く。 */
  private void values(SchemaDigest digest, Vocabulary<?> vocabulary) {
    digest.with(name(vocabulary.type()), vocabulary);
  }

  /** フィールドごとに名前・書き方・語彙・繰り返しを書き、値の enum を集める。 */
  private void appendBounded(
      SchemaDigest digest, Class<?> type, Map<Class<?>, Vocabulary<?>> valueTypes) {
    StringBuilder fields = new StringBuilder();
    for (Object constant : constants(type)) {
      BoundedField field = (BoundedField) constant;
      if (!field.in(generation)) continue;
      FieldSpec spec = field.spec(variant);
      fields.append(constant).append(':').append(spec.describe()).append(',');
      if (spec.values() != null) valueTypes.putIfAbsent(spec.values().type(), spec.values());
    }
    digest.with(SchemaDigest.name(type), fields);
  }

  /**
   * 遷移ごとのキーの範囲。キーは局・席・牌の順に並ぶ。コードの番号は、局・席・牌の範囲をまたいで続けて振る。
   *
   * @param round 局のキーの数
   * @param seat 席のキーの数
   * @param tile 牌のキーの数
   * @param codes コードの総数
   */
  public record Keys(int round, int seat, int tile, int codes) {

    /** キーの総数。 */
    public int count() {
      return round + seat + tile;
    }
  }

  /**
   * 局・席・牌のどれか 1 つの、キーとコードの範囲。
   *
   * @param firstKey 範囲の最初のキーの列
   * @param firstCode 範囲の最初のコード
   * @param keys 範囲のキーの数
   * @param codes 範囲のコードの数
   */
  public record KeyRange(int firstKey, int firstCode, int keys, int codes) {}
}
