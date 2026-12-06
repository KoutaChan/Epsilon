package com.epsilon.prism.kernel;

import java.util.List;
import java.util.Objects;

/**
 * ネットワークの形の記述。ネットワークの層の並び（{@code PrismShape.layers()}）、WeightPack のヘッダー、
 * native（{@code weight_pack_format.h} の {@code Architecture}）は、どれもこの記述を読む。
 *
 * <p>バックボーンは、全トークンの層が 1 つ以上続いた後に、局・席・牌の層が 1 つ以上続く。層の数は合わせて
 * {@link #MIN_DEPTH}〜{@link #MAX_DEPTH}。全トークンの層の FFN は、トークンの型で分けない。局・席・牌の層は、イベントの残差を
 * 書き換えない。
 *
 * @param hidden 残差ストリームの幅 H（専用カーネルが対応する幅）
 * @param epsilon RMSNorm で二乗の平均に足す小さな値
 * @param scale Attention のロジットに掛ける尺度
 * @param tau 集約の温度
 * @param layers バックボーンの層（入力に近い順）
 * @param candidateFfn 候補層の FFN の幅
 * @param stages 候補層の段の組み方
 * @param gate ヘッドの隠れ層の幅 G（打牌の値とゲートのヘッドで共通。{@link #GATE_STEP} の倍数）
 * @param gateKinds ゲートの種類の数
 * @param roles 価値グラフでの手の扱いの種類の数
 * @param counts 四人打ちか三人打ちかで決まる数
 */
public record CollectionArchitecture(
    int hidden,
    float epsilon,
    float scale,
    float tau,
    List<EncoderLayerShape> layers,
    int candidateFfn,
    CandidateStages stages,
    int gate,
    int gateKinds,
    int roles,
    TokenCounts counts) {

  /** 宣言された層と候補段を、配布済みの pack の形に変換する。 */
  public static CollectionArchitecture from(ModelSchema.Model model) {
    var layers =
        model.layers().stream()
            .map(
                layer ->
                    new EncoderLayerShape(
                        LayerRole.valueOf(layer.queries().name()),
                        layer.ffn() == ModelSchema.FeedForward.SHARED
                            ? new FeedForwardShape.Shared(layer.contextWidth())
                            : new FeedForwardShape.Typed(layer.contextWidth(), layer.tileWidth())))
            .toList();
    long gates =
        model.roles().stream()
            .filter(
                role ->
                    switch (role.composition()) {
                      case DISCARD_VALUE, ZERO -> false;
                      default -> true;
                    })
            .count();
    return new CollectionArchitecture(
        model.hidden(),
        model.epsilon(),
        model.attentionScale(),
        model.temperature(),
        layers,
        model.candidateWidth(),
        CandidateStages.of(model.stages()),
        model.gateWidth(),
        Math.toIntExact(gates),
        model.roles().size(),
        new TokenCounts(
            model.seats(),
            model.tiles(),
            model.keyCodes(),
            model.tileRelations(),
            model.maxEvents()));
  }

  /** カーネルが前提にしている H。 */
  public static final int HIDDEN = CollectionCapabilities.STANDARD_WIDTH;

  public static final int HEAD_WIDTH = 16;

  /** G はこの値の倍数にする。B とゲートのタイル積和が、列をこの幅ずつ処理するため。 */
  public static final int GATE_STEP = CollectionCapabilities.limit("GateStep");

  public static final int MIN_DEPTH = 2;

  public static final int MAX_DEPTH = 3;

  /** 価値ヘッドで区別できる手の扱いの数。扱いごとに表を 1 行使う。 */
  public static final int MAX_ROLES = CollectionCapabilities.limit("MaxRoles");

  public static final int MIN_SEATS = CollectionCapabilities.limit("MinSeats");

  /** 席の数の上限。関係のコードのうち席を表す値は、最大で席の数の 3 倍になる。4 席までなら 4 bit に収まる。 */
  public static final int MAX_SEATS = CollectionCapabilities.limit("MaxSeats");

  /** 推論と学習で、牌の関係の表を共有メモリに置ける牌種数の上限。 */
  public static final int MAX_TILES = CollectionCapabilities.limit("MaxTiles");

  /** 固定クエリの層と候補層で、1 行のタイルに収まる局・席・牌のトークン数の上限。 */
  public static final int MAX_FIXED_TOKENS = CollectionCapabilities.limit("MaxFixedTokens");

  /** 関係のコードと Attention の計算で、1 行分を共有メモリに置けるトークン数の上限。 */
  public static final int MAX_ROW_TOKENS = CollectionCapabilities.limit("MaxRowTokens");

  /** コードの表の行の上限。遷移のコードは UINT8 で、2 段目のコードもその後ろに続く。 */
  public static final int MAX_CODES = CollectionCapabilities.U8_CODES - 1;

  /** 1 層を書くのに使う int の数（層の種類、型ごとの FFN か、組ごとの FFN の幅）。 */
  private static final int LAYER_INTS = 2 + TokenGroup.values().length;

  /** native の {@code Architecture} の int の数。 */
  public static final int INTS = 5 + MAX_DEPTH * LAYER_INTS + 5 + 5;

  /**
   * 記述を確かめる。
   *
   * @throws IllegalArgumentException 決まりを外れるとき
   */
  public CollectionArchitecture {
    Objects.requireNonNull(stages, "stages");
    Objects.requireNonNull(counts, "counts");
    layers = List.copyOf(layers);
    CollectionCapabilities.Width capability = CollectionCapabilities.width(hidden);
    if (capability == null
        || (!capability.standard() && !capability.core())
        || (stages.reread() && !capability.reread())) {
      throw new IllegalArgumentException(
          "Collection kernels do not support hidden " + hidden + " with " + stages);
    }
    for (float value : new float[] {epsilon, scale, tau}) {
      if (!(value > 0f) || !Float.isFinite(value)) {
        throw new IllegalArgumentException(
            "epsilon, scale and tau must be positive and finite: "
                + epsilon
                + ", "
                + scale
                + ", "
                + tau);
      }
    }
    if (layers.size() < MIN_DEPTH || layers.size() > MAX_DEPTH) {
      throw new IllegalArgumentException(
          "depth must be " + MIN_DEPTH + ".." + MAX_DEPTH + ", got " + layers.size());
    }
    int allTokens = 0;
    while (allTokens < layers.size() && layers.get(allTokens).role() == LayerRole.ALL_TOKENS) {
      allTokens++;
    }
    if (allTokens == 0 || allTokens == layers.size()) {
      throw new IllegalArgumentException(
          "the backbone needs all-token layers followed by fixed-token layers: " + layers);
    }
    for (int layer = 0; layer < layers.size(); layer++) {
      EncoderLayerShape spec = layers.get(layer);
      if (layer >= allTokens && spec.role() != LayerRole.FIXED_TOKENS) {
        throw new IllegalArgumentException(
            "an all-token layer follows a fixed-token layer: " + layers);
      }
      if (spec.role() == LayerRole.ALL_TOKENS && !(spec.ffn() instanceof FeedForwardShape.Shared)) {
        throw new IllegalArgumentException(
            "all-token layer " + layer + " must have a shared FFN, got " + spec.ffn());
      }
    }
    if (candidateFfn <= 0 || candidateFfn % FeedForwardShape.CHUNK != 0) {
      throw new IllegalArgumentException(
          "candidate ffn must be a positive multiple of "
              + FeedForwardShape.CHUNK
              + ", got "
              + candidateFfn);
    }
    if (gate <= 0 || gate % GATE_STEP != 0) {
      throw new IllegalArgumentException(
          "gate must be a positive multiple of " + GATE_STEP + ", got " + gate);
    }
    if (gateKinds <= 0 || gateKinds > roles || roles > MAX_ROLES) {
      throw new IllegalArgumentException(
          "need 0 < gate kinds <= roles <= " + MAX_ROLES + ", got " + gateKinds + " and " + roles);
    }
    if (counts.seats() < MIN_SEATS || counts.seats() > MAX_SEATS) {
      throw new IllegalArgumentException(
          "seats must be " + MIN_SEATS + ".." + MAX_SEATS + ", got " + counts.seats());
    }
    if (counts.tiles() > MAX_TILES) {
      throw new IllegalArgumentException(
          "tiles must be at most " + MAX_TILES + ", got " + counts.tiles());
    }
    if (counts.fixed() > MAX_FIXED_TOKENS || counts.rowTokens() > MAX_ROW_TOKENS) {
      throw new IllegalArgumentException(
          "rows of "
              + counts.fixed()
              + " fixed and "
              + counts.rowTokens()
              + " tokens exceed "
              + MAX_FIXED_TOKENS
              + " and "
              + MAX_ROW_TOKENS);
    }
    if (counts.rereadCodes() > MAX_CODES) {
      throw new IllegalArgumentException(
          "code tables of " + counts.rereadCodes() + " rows exceed " + MAX_CODES);
    }
  }

  /** バックボーンの層の数 L。 */
  public int depth() {
    return layers.size();
  }

  /** Attention の幅 A = H/2（ヘッドの幅 16 × ヘッドの数 H/32）。 */
  public int attention() {
    return hidden / 2;
  }

  /** ヘッドの数 H/32。 */
  public int heads() {
    return attention() / HEAD_WIDTH;
  }

  /**
   * バックボーンの層を返す。
   *
   * @param layer 層の番号（0 から）
   * @return 層
   */
  public EncoderLayerShape layer(int layer) {
    return layers.get(layer);
  }

  /** 全トークンの層の数。局・席・牌の層は、この番号から始まる。 */
  public int allTokenLayers() {
    int count = 0;
    while (layers.get(count).role() == LayerRole.ALL_TOKENS) {
      count++;
    }
    return count;
  }

  /** 局・席・牌の層の数。 */
  public int fixedLayers() {
    return depth() - allTokenLayers();
  }

  /**
   * 局・席・牌の層の中の番号を返す（最初の局・席・牌の層が 0）。
   *
   * @param layer 局・席・牌の層の番号
   * @return 局・席・牌の層の中の番号
   * @throws IllegalArgumentException 局・席・牌の層でないとき
   */
  public int fixedIndex(int layer) {
    if (layer < 0 || layer >= depth() || layers.get(layer).role() != LayerRole.FIXED_TOKENS) {
      throw new IllegalArgumentException(
          "layer " + layer + " is not a fixed-token layer of " + layers);
    }
    return layer - allTokenLayers();
  }

  /**
   * 最後の全トークンの層で作ったイベントのキーとバリューを再利用する固定クエリの層の数。最初の固定クエリの層
   * だけは、全トークンの正規化した入力から射影する。イベントのキーとバリューは、層 l の分を {@code fixedIndex(l) − 1} 番目に
   * 置く。
   */
  public int copiedEventLayers() {
    return fixedLayers() - 1;
  }

  /** 候補層の 2 段目を持つなら true。 */
  public boolean reread() {
    return stages.reread();
  }

  /**
   * 候補層の 2 段目が引くコードの表の行数を返す。イベントも読む 2 段目は、遷移のコードの後ろにイベントのキーの行を持つ。
   *
   * @return 表の行数
   */
  public int rereadCodes() {
    return stages.events() ? counts.rereadCodes() : counts.keyCodes();
  }

  /** 最後の正規化がゲインを持つ組。最後の層の FFN の組と同じ。 */
  public List<TokenGroup> finalGroups() {
    return layers.getLast().ffn().groups();
  }

  /**
   * この形に、重みのバッファのその項目があるかを返す。
   *
   * @param weight 重みのバッファ
   * @param entry 項目（{@link WeightField.Index} の番号）
   * @return あるなら true
   */
  public boolean holds(WeightField weight, int entry) {
    return switch (weight.index()) {
      case SINGLE ->
          entry == 0
              && (!weight.reread()
                  || (weight == WeightField.REREAD_EVENT_NORM ? stages.events() : reread()));
      case LAYER -> entry >= 0 && entry < depth();
      case FFN -> {
        if (entry == WeightField.CANDIDATE_FFN) {
          yield true;
        }
        int layer = entry / TokenGroup.values().length;
        yield entry >= 0
            && layer < depth()
            && layers
                .get(layer)
                .ffn()
                .groups()
                .contains(TokenGroup.values()[entry % TokenGroup.values().length]);
      }
      case GROUP ->
          entry >= 0
              && entry < TokenGroup.values().length
              && finalGroups().contains(TokenGroup.values()[entry]);
    };
  }

  /**
   * FFN の重みの項目について、その FFN の幅を返す。
   *
   * @param entry 項目（{@link WeightField#ffnEntry} か {@link WeightField#CANDIDATE_FFN}）
   * @return FFN の幅
   * @throws IllegalArgumentException この形にない項目のとき
   */
  public int ffnWidth(int entry) {
    if (entry == WeightField.CANDIDATE_FFN) {
      return candidateFfn;
    }
    int groups = TokenGroup.values().length;
    if (entry < 0 || entry / groups >= depth()) {
      throw new IllegalArgumentException(
          "FFN entry " + entry + " is outside the " + depth() + " layers");
    }
    return layers.get(entry / groups).ffn().width(TokenGroup.values()[entry % groups]);
  }

  /**
   * native の {@code Architecture} と同じ並びの int の列を返す。float はビットのまま入れる。層の数を超えた分の層は、層の種類を −1 に
   * し、残りを 0 にする。
   *
   * @return {@link #INTS} 個の int
   */
  public int[] encode() {
    int[] ints = new int[INTS];
    int at = 0;
    ints[at++] = hidden;
    ints[at++] = Float.floatToRawIntBits(epsilon);
    ints[at++] = Float.floatToRawIntBits(scale);
    ints[at++] = Float.floatToRawIntBits(tau);
    ints[at++] = depth();
    for (int layer = 0; layer < MAX_DEPTH; layer++) {
      if (layer >= depth()) {
        ints[at] = -1;
        at += LAYER_INTS;
        continue;
      }
      EncoderLayerShape spec = layers.get(layer);
      ints[at++] = spec.role().ordinal();
      ints[at++] = spec.ffn() instanceof FeedForwardShape.Typed ? 1 : 0;
      for (TokenGroup group : TokenGroup.values()) {
        ints[at++] = spec.ffn().groups().contains(group) ? spec.ffn().width(group) : 0;
      }
    }
    ints[at++] = candidateFfn;
    ints[at++] = stages.ordinal();
    ints[at++] = gate;
    ints[at++] = gateKinds;
    ints[at++] = roles;
    ints[at++] = counts.seats();
    ints[at++] = counts.tiles();
    ints[at++] = counts.keyCodes();
    ints[at++] = counts.tileRelations();
    ints[at++] = counts.maxEvents();
    if (at != INTS) {
      throw new IllegalStateException("encoded " + at + " ints, expected " + INTS);
    }
    return ints;
  }
}
