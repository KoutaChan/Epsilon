package com.epsilon.prism.model;

import com.epsilon.prism.input.InputFeature;
import com.epsilon.prism.input.InputFormat;
import com.epsilon.prism.input.TileTokens;
import com.epsilon.prism.kernel.CandidateStages;
import com.epsilon.prism.kernel.CollectionArchitecture;
import com.epsilon.prism.kernel.EncoderLayerShape;
import com.epsilon.prism.kernel.FeedForwardShape;
import com.epsilon.prism.kernel.LayerRole;
import com.epsilon.prism.kernel.TokenCounts;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Set;

/**
 * 局・席・牌とイベントをトークンとして処理するネットワークの形。
 * 形の型が保存形式を決める。model.json に保存し、開くときに重みと照合する。
 *
 * <p>Attention の幅 A = H/2（1 ヘッド 16 次元で H/32 ヘッド）と、RMSNorm の ε = 1e-5·256/H は、幅 H から決まる。
 *
 * <p>バックボーンの各層の役目と FFN の幅は {@link TokenTrunk#layers()} が決める。{@link V2} では、最後の層だけが局・席・牌のトークンをクエリにし、
 * ほかの層は全てのトークンをクエリにする。FFN は全ての層と候補層で同じ幅 F を使う。{@link V3} では、層 0 だけが全てのトークンをクエリに
 * してイベントのトークンも書き換える（FFN の幅は F）。層 1 から後は局・席・牌のトークンだけをクエリにし、イベントのトークンは層 0 の出力の
 * ままキーとバリューとして読む。
 */
public sealed interface PrismShape permits PrismShape.TokenTrunk {

  /** この形の入力を符号化する形式。 */
  default InputFormat inputFormat(InputFormat base) {
    return InputFormat.of(base.variant(), inputFeatures());
  }

  /** この形が使う入力の機能。 */
  default Set<InputFeature> inputFeatures() {
    return Set.of();
  }

  /** 候補層の Attention に加える計算を返す。 */
  default CandidateLayer.Features candidateFeatures(InputFormat format) {
    return CandidateLayer.Features.STANDARD;
  }

  /** 指定した層の Attention と FFN を作る。 */
  default EncoderLayer encoder(int layer, InputFormat format) {
    return new EncoderLayer(this, layer, format);
  }

  int HEAD_WIDTH = 16;

  /** RMSNorm の ε の、幅 {@link #NORM_REFERENCE_WIDTH} での値。 */
  double NORM_EPSILON = 1e-5;

  /**
   * RMSNorm の ε の基準の幅。ε は幅に反比例させ、この幅で {@link #NORM_EPSILON} になる。配布済みの V2・V3 の重みはこの ε で学んだので、
   * 値は変えない。
   */
  int NORM_REFERENCE_WIDTH = 256;

  /** バックボーンの層の数の下限。 */
  int MIN_DEPTH = 2;

  /** バックボーンの層の数の上限。 */
  int MAX_DEPTH = 3;

  /** バックボーンの層の数の既定値。 */
  int DEFAULT_DEPTH = 2;

  /**
   * 型ごとの FFN を持たない形。
   *
   * @param hidden 隠れ状態の幅 H（32 の倍数）
   * @param ffn FFN の幅 F（128 の倍数）。バックボーンと候補層の全ての層がこの幅を使う
   * @param gate ヘッドの隠れ層の幅 G（64 の倍数。B とゲートで同じ）
   * @param depth バックボーンの層の数 L（{@link #MIN_DEPTH} から {@link #MAX_DEPTH}）
   */
  record V2(int hidden, int ffn, int gate, int depth) implements TokenTrunk {

    /**
     * 形を確かめる。
     *
     * @throws IllegalArgumentException 幅が倍数の決まりを外れるか、深さが範囲の外のとき
     */
    public V2 {
      requireWidths(hidden, ffn, gate);
      requireDepth(depth);
    }

    /**
     * 候補層の 2 段目を持たない。
     *
     * @return false
     */
    @Override
    public boolean reread() {
      return false;
    }
  }

  /**
   * 型ごとの FFN を持つ形。深さは {@link #DEPTH} で、層 1 から後の層では、局・席のトークンと牌のトークンが別々の FFN を通る。
   *
   * @param hidden 隠れ状態の幅 H（32 の倍数）
   * @param ffn 層 0 の FFN の幅 F（128 の倍数）
   * @param gate ヘッドの隠れ層の幅 G（64 の倍数。B とゲートで同じ）
   * @param tile 牌のトークンの FFN の幅（128 の倍数）
   * @param context 局・席のトークンの FFN の幅（128 の倍数）
   * @param candidate 候補層の FFN の幅（128 の倍数）
   * @param reread 候補層の 2 段目（遷移ごとにイベントを読み直す、Attention だけの段）を持つなら true
   */
  record V3(int hidden, int ffn, int gate, int tile, int context, int candidate, boolean reread)
      implements TokenTrunk {

    /** バックボーンの層の数。 */
    public static final int DEPTH = 3;

    /**
     * 形を確かめる。
     *
     * @throws IllegalArgumentException 幅が倍数の決まりを外れるとき
     */
    public V3 {
      requireWidths(hidden, ffn, gate);
      requireFfn("tile", tile);
      requireFfn("context", context);
      requireFfn("candidate", candidate);
    }

    /**
     * バックボーンの層の数を返す。
     *
     * @return {@link #DEPTH}
     */
    @Override
    public int depth() {
      return DEPTH;
    }
  }

  /**
   * 隠れ状態の幅 H を返す。
   *
   * @return H
   */
  int hidden();

  /**
   * ヘッドの隠れ層の幅 G を返す。
   *
   * @return G
   */
  int gate();

  /** 埋め込みに適用するトークン層を入力側から順に返す。 */
  List<EncoderLayerShape> layers();

  private static EncoderLayerShape allTokens(int ffn) {
    return new EncoderLayerShape(LayerRole.ALL_TOKENS, new FeedForwardShape.Shared(ffn));
  }

  /** 候補層が ΣC と K を持つなら true。 */
  default boolean candidateSegments() {
    return inputFeatures().contains(InputFeature.CANDIDATE_SEGMENTS);
  }

  int ffn();

  int depth();

  boolean reread();

  /** 候補の段数と、2 段目が読むトークン。 */
  default CandidateStages candidateStages() {
    return reread() ? CandidateStages.REREAD : CandidateStages.ONE;
  }

  /** 局・席・牌とイベントに対して層を重ねる幹。 */
  sealed interface TokenTrunk extends PrismShape permits V2, V3, V4 {
    /**
     * バックボーンの各層の役目と FFN の幅を返す。
     *
     * @return 層（入力に近い順）
     */
    @Override
    default List<EncoderLayerShape> layers() {
      List<EncoderLayerShape> layers = new ArrayList<>();
      switch (this) {
        case V2 v2 -> {
          EncoderLayerShape allTokens = allTokens(v2.ffn());
          for (int layer = 0; layer < v2.depth() - 1; layer++) {
            layers.add(allTokens);
          }
          layers.add(
              new EncoderLayerShape(LayerRole.FIXED_TOKENS, new FeedForwardShape.Shared(v2.ffn())));
        }
        case V4 v4 -> {
          layers.add(allTokens(v4.ffn()));
          for (int layer = 1; layer < v4.depth(); layer++) {
            layers.add(
                new EncoderLayerShape(
                    LayerRole.FIXED_TOKENS, new FeedForwardShape.Shared(v4.ffn())));
          }
        }
        case V3 v3 -> {
          layers.add(allTokens(v3.ffn()));
          for (int layer = 1; layer < V3.DEPTH; layer++) {
            layers.add(
                new EncoderLayerShape(
                    LayerRole.FIXED_TOKENS, new FeedForwardShape.Typed(v3.context(), v3.tile())));
          }
        }
      }
      return List.copyOf(layers);
    }
  }

  /**
   * 入口と幹の各層の後に牌の近傍和を取り、全トークンの双方向の Attention で公開履歴を読む。牌の入力に相手の読みの事実
   * （{@link InputFeature#READING_FACTS}）と、自分の手番でその牌を打った後の手の事実（{@link InputFeature#DISCARD_FACTS}）を、
   * 席の入力に公開した面子から見てまだ作れる役（{@link InputFeature#YAKU_FACTS}）を持つ。盤の段は {@link BoardLayout.Group} の全ての
   * 近傍の組（同じ色の ±3 まで）の和を取り、候補層は遷移ごとに局・席・牌を読み直す 2 段目（{@link CandidateStages#FIXED_REREAD}）を持つ。
   *
   * @param hidden 隠れ状態の幅 H（64 の倍数）。ヘッドの隠れ層の幅 G も同じ
   * @param depth バックボーンの層の数 L（{@link #MIN_DEPTH} から {@link #MAX_DEPTH}）。層 0 が全トークンを更新し、後の層は局・席・牌を更新する
   * @param ffn 幹の層の FFN の幅（128 の倍数）
   * @param candidate 候補層の FFN の幅（128 の倍数）
   */
  record V4(int hidden, int depth, int ffn, int candidate) implements TokenTrunk {

    /** 隠れ状態の幅の既定値。 */
    public static final int HIDDEN = 256;

    /** 幹の層と候補層の FFN の幅の既定値。 */
    public static final int FFN = 1536;

    private static final Set<InputFeature> FEATURES =
        Set.copyOf(
            EnumSet.of(
                InputFeature.CANDIDATE_SEGMENTS,
                InputFeature.PUBLIC_ORDER_EVENTS,
                InputFeature.TILE_RANK_SUIT,
                InputFeature.CROSS_SUIT_RANK_DELTA,
                InputFeature.ABORTIVE_DISCARDS,
                InputFeature.BOARD_TILES,
                InputFeature.READING_FACTS,
                InputFeature.YAKU_FACTS,
                InputFeature.DISCARD_FACTS));

    /**
     * 形を確かめる。
     *
     * @throws IllegalArgumentException 幅が倍数の決まりを外れるか、深さが範囲の外のとき
     */
    public V4 {
      requireWidths(hidden, ffn, hidden);
      requireFfn("candidate", candidate);
      requireDepth(depth);
    }

    /** 幅・深さ・FFN の幅が既定（{@link #HIDDEN}・{@link #DEFAULT_DEPTH}・{@link #FFN}）の形を作る。 */
    public V4() {
      this(HIDDEN, DEFAULT_DEPTH, FFN, FFN);
    }

    @Override
    public int gate() {
      return hidden();
    }

    /**
     * 候補層の 2 段目を持つ。
     *
     * @return true
     */
    @Override
    public boolean reread() {
      return true;
    }

    /** 2 段目は局・席・牌だけを読む。この幹は、最後の正規化の後にイベントの表現を持たない。 */
    @Override
    public CandidateStages candidateStages() {
      return CandidateStages.FIXED_REREAD;
    }

    @Override
    public Set<InputFeature> inputFeatures() {
      return FEATURES;
    }

    @Override
    public CandidateLayer.Features candidateFeatures(InputFormat format) {
      return new CoreCandidate(this, format);
    }
  }

  private static void requireWidths(int hidden, int ffn, int gate) {
    if (hidden <= 0 || hidden % (2 * HEAD_WIDTH) != 0) {
      throw new IllegalArgumentException("hidden must be a positive multiple of 32: " + hidden);
    }
    requireFfn("ffn", ffn);
    if (gate <= 0 || gate % CollectionArchitecture.GATE_STEP != 0) {
      throw new IllegalArgumentException(
          "gate must be a positive multiple of " + CollectionArchitecture.GATE_STEP + ": " + gate);
    }
  }

  private static void requireDepth(int depth) {
    if (depth < MIN_DEPTH || depth > MAX_DEPTH) {
      throw new IllegalArgumentException(
          "depth must be " + MIN_DEPTH + " to " + MAX_DEPTH + ": " + depth);
    }
  }

  private static void requireFfn(String name, int width) {
    if (width <= 0 || width % FeedForwardShape.CHUNK != 0) {
      throw new IllegalArgumentException(
          name + " must be a positive multiple of " + FeedForwardShape.CHUNK + ": " + width);
    }
  }

  /**
   * 系譜を始めるときの形を返す。H 256・F 512・G 256 で、深さは既定の 2。
   *
   * @return 形
   */
  static V2 standard() {
    return standard(DEFAULT_DEPTH);
  }

  /**
   * 系譜を始めるときの幅（H 256・F 512・G 256）で、深さだけを選んだ形を返す。
   *
   * @param depth バックボーンの層の数
   * @return 形
   */
  static V2 standard(int depth) {
    return new V2(256, 512, 256, depth);
  }

  /**
   * ネットワークの形式を返す。
   *
   * @return 形の型に対応する保存形式
   */
  default PrismArchitecture architecture() {
    return switch (this) {
      case V2 v2 -> PrismArchitecture.V2;
      case V3 v3 -> PrismArchitecture.V3;
      case V4 v4 -> PrismArchitecture.V4;
    };
  }

  /**
   * Attention の幅 A を返す。
   *
   * @return H/2
   */
  default int attention() {
    return hidden() / 2;
  }

  /**
   * Attention のヘッドの数を返す。
   *
   * @return H/32
   */
  default int heads() {
    return attention() / HEAD_WIDTH;
  }

  /**
   * RMSNorm の ε を返す。
   *
   * @return {@link #NORM_EPSILON}·{@link #NORM_REFERENCE_WIDTH}/H
   */
  default double epsilon() {
    return NORM_EPSILON * NORM_REFERENCE_WIDTH / hidden();
  }

  /**
   * 候補層の FFN の幅を返す。
   *
   * @return {@link V2} なら F、{@link V3}・{@link V4} なら候補層の幅
   */
  default int candidateFfn() {
    return switch (this) {
      case V2 v2 -> v2.ffn();
      case V3 v3 -> v3.candidate();
      case V4 v4 -> v4.candidate();
    };
  }

  /**
   * 入力形式で決まる、推論カーネルが使うトークンや関係の種類の数とイベント数の上限を返す。牌の数は 1 行あたりの牌のトークンの数で、牌の関係の表（{@link TileTokens#relations()}）
   * はその 2 乗の大きさになる。関係のクラスの数は、形式の関係の集合（{@link InputFormat#tileRelations}）が持つ種類の数。
   *
   * @param format 入力形式
   * @return 席の数、牌の数、遷移のキーのコードの数、牌の関係のクラスの数、イベントの数の上限
   * @throws IllegalArgumentException 局が 1 トークンでない形式のとき
   */
  static TokenCounts counts(InputFormat format) {
    InputFormat.Keys keys = format.keys();
    if (keys.round() != 1) {
      throw new IllegalArgumentException(
          "the collection kernels need one round token per row, got " + keys.round());
    }
    return new TokenCounts(
        keys.seat(),
        keys.tile(),
        keys.codes(),
        format.tileRelations().classes(),
        format.maxEvents());
  }
}
