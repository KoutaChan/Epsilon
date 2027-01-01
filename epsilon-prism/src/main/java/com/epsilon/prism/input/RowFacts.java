package com.epsilon.prism.input;

import com.epsilon.agent.facts.SeatFacts;
import com.epsilon.agent.facts.TileCounts;
import com.epsilon.agent.observe.Observation;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.EngineDecisionKind;
import com.epsilon.mahjong.rules.AbortiveDraw;
import com.epsilon.mahjong.rules.RuleFlag;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.score.RiichiState;
import com.epsilon.mahjong.score.SetYaku;
import com.epsilon.mahjong.tile.Tiles;
import com.epsilon.prism.input.InputSchema.OpenSuit;

/** 各列が共有する、1 回の判断の公開情報と手牌の解析結果。 */
final class RowFacts {
  private static final int NONE = -1;

  /** 副露の欄で、面子の種類（チー・ポン・槓）に使う下位のビットの数。抜き北の枚数はその上のビットに置く。 */
  static final int MELD_KIND_BITS = 3;

  /**
   * 副露の欄の値の上限を返す。面子の種類のビットが全て立ち、抜きドラのあるルールでは抜き北が全て抜かれたときの値。
   *
   * @param nuki 抜きドラのあるルールなら true
   */
  static int maxMeldValue(boolean nuki) {
    int kinds = (1 << MELD_KIND_BITS) - 1;
    return nuki ? Tiles.COPIES << MELD_KIND_BITS | kinds : kinds;
  }

  Observation observation;
  final Variant variant;
  final int seatCount;
  final int firstSeat;
  final int firstTile;
  final int[] declaration;
  final int[] lastDiscard;

  /** 席ごとの最初の打牌の種類。{@link #abortIfPassed} が、途切れていない第一巡の終わりにだけ書く。 */
  private final int[] firstDiscards;

  /** 途中流局の材料。巡を途切れさせた出来事・全席の槓・1 席の槓の最多・立直している相手の数。 */
  private int interruptions;

  private int kans;
  private int mostKans;
  private int otherRiichi;

  final int tileCount;
  final TileTokens tokens;
  private final boolean publicOrder;
  final boolean nuki;
  final boolean chi;
  final OpenSuit[] openSuits;
  final EventTable events;
  final TileCounts tiles;
  final SeatFacts seatFacts;
  final SuitCanonicalizer suits;

  /** 席の副露から分かる値。形式がそのどれも書かなければ null。 */
  final PublicSeatFacts seats;

  final TileSafety safety;

  /** 相手の読みの事実。形式が書かなければ null。 */
  private final ReadingFacts reading;

  final ScoreLadder ladder;
  final TransitionHands hands = new TransitionHands();
  final ShapeAnalysis shapes;
  final WaitScoring waits;
  private final WaitProjection projection;
  final WinFacts wins;
  private int[] tokenOf;
  int[] physicalOf;
  boolean thirteen;
  private boolean projectionReady;

  long currentWaits;
  long currentUkeire;
  RiichiState selfRiichi;
  boolean furitenTemporary;

  RowFacts(InputFormat schema) {
    variant = schema.variant();
    seatCount = variant.seats();
    firstSeat = schema.block(InputSchema.KeyBlock.SEAT).firstKey();
    firstTile = schema.block(InputSchema.KeyBlock.TILE).firstKey();
    declaration = new int[seatCount];
    lastDiscard = new int[seatCount];
    firstDiscards = new int[seatCount];
    tokens = schema.tileTokens();
    tileCount = tokens.count();
    publicOrder = schema.generation() == InputGeneration.V4;
    nuki = variant.has(RuleFlag.NUKI);
    chi = variant.has(RuleFlag.CHI);
    openSuits =
        tokens.movable(Tiles.Group.MAN)
            ? new OpenSuit[] {OpenSuit.FIRST, OpenSuit.SECOND, OpenSuit.THIRD}
            : new OpenSuit[] {OpenSuit.MANZU, OpenSuit.FIRST, OpenSuit.SECOND};
    events = new EventTable(variant);
    tiles = new TileCounts(variant);
    seatFacts = new SeatFacts(variant);
    suits = new SuitCanonicalizer(variant);
    seats = schema.generation() == InputGeneration.V2 ? new PublicSeatFacts(variant) : null;
    projection = new WaitProjection(schema.generation().utility);
    wins = new WinFacts(schema.generation().utility);
    safety = new TileSafety(seatCount);
    reading = schema.generation() == InputGeneration.V4 ? new ReadingFacts(seatCount) : null;
    ladder = new ScoreLadder(variant);
    shapes = new ShapeAnalysis(variant);
    waits = new WaitScoring(variant);
    tokenOf = suits.tileOrder().tokenOf;
    physicalOf = suits.tileOrder().physicalOf;
  }

  void load(Observation o) {
    observation = o;
    if (o.variant() != variant) {
      throw new IllegalArgumentException(
          "Variant mismatch: expected " + variant + " but found " + o.variant());
    }
    events.load(o, tiles, seatFacts);
    for (int seat = 0; seat < seatCount; seat++) {
      declaration[seat] = events.position(events.riichiDeclaration(seat));
      lastDiscard[seat] = events.position(events.lastDiscard(seat));
    }
    suits.load(o, events, tiles);
    tokenOf = suits.tileOrder().tokenOf;
    physicalOf = suits.tileOrder().physicalOf;
    if (seats != null) {
      seats.load(o, seatFacts, tiles);
    }
    safety.load(events, seatFacts);
    if (reading != null) {
      reading.load(events);
    }
    ladder.load(o);
    projectionReady = false;
    hands.load(o, tiles, seatFacts);
    shapes.reset();
    selfRiichi = o.riichi(0);
    furitenTemporary = o.furitenTemporary();
    AfterHand current = hands.current();
    thirteen = current.effectiveTileCount() == Variant.HAND;
    currentWaits = 0L;
    currentUkeire = 0L;
    if (thirteen) {
      shapes.analyze(current, tiles, ShapeAnalysis.CURRENT);
      currentWaits = shapes.waits();
      currentUkeire = shapes.ukeire();
    }
    interruptions = o.callMade() ? 1 : 0;
    kans = 0;
    mostKans = 0;
    otherRiichi = 0;
    for (int seat = 0; seat < seatCount; seat++) {
      interruptions += o.nuki(seat);
      kans += seatFacts.kans(seat);
      mostKans = Math.max(mostKans, seatFacts.kans(seat));
      if (seat > 0 && o.riichi(seat) != RiichiState.NONE) {
        otherRiichi++;
      }
    }
  }

  WaitProjection projection() {
    if (!projectionReady) {
      projection.load(observation);
      projectionReady = true;
    }
    return projection;
  }

  /** 物理の牌の種類を、正準化した牌のトークンに変える。負の値（牌なし）には「なし」を返す。 */
  int token(int physicalTile) {
    if (physicalTile < 0) {
      return NONE;
    }
    int token = tokenOf[physicalTile];
    if (token < 0) {
      throw new IllegalStateException(variant + " has no tile kind " + physicalTile);
    }
    return token;
  }

  /** イベントのフィールドと関係の属性に書く牌の番号。V2 は色を並べ替えた牌、V4 は元の牌。 */
  int eventTile(int physicalTile) {
    return publicOrder ? tokens.token(physicalTile) : token(physicalTile);
  }

  /**
   * この先に鳴きと北抜きがないときの、自分の残りツモの回数。次に山から引く席から数えて、自分の番が何回来るかを数える。手番と鳴いた後の打牌
   * では下家が次に引き、他家の応答では打牌した席の下家が次に引く。槍槓と、抜いた北への応答では、宣言した席が嶺上牌を 1 枚引いて山が 1 枚
   * 減った後に、その席の下家が次に引く。
   */
  int drawsLeft(Observation o) {
    EngineDecisionKind kind = o.decisionKind();
    int ahead =
        switch (kind) {
          case TURN, POST_CALL_DAHAI -> seatCount;
          case RESPONSE, CHANKAN, NUKI_RESPONSE -> Math.floorMod(-o.lastEventSeat(), seatCount);
        };
    int wall = o.remainingWall();
    if (kind == EngineDecisionKind.CHANKAN || kind == EngineDecisionKind.NUKI_RESPONSE) {
      wall--;
    }
    return wall < ahead ? 0 : (wall - ahead) / seatCount + 1;
  }

  /** 南場の最後の局から、西場の最後の局の 1 つ前までで、トップが返し点に届いていない（このままなら半荘が続く）。 */
  boolean westPossible(Observation o) {
    int kyoku = o.kyoku();
    if (kyoku < variant.lastRound() || kyoku >= variant.finalRound()) {
      return false;
    }
    int top = Integer.MIN_VALUE;
    for (int seat = 0; seat < seatCount; seat++) {
      top = Math.max(top, o.score(seat));
    }
    return top < variant.returnPoints();
  }

  OpenSuit openSuit(int physicalSuit) {
    if (physicalSuit == PublicSeatFacts.MIXED) {
      return null;
    }
    return physicalSuit == PublicSeatFacts.HONORS
        ? OpenSuit.HONORS
        : openSuits[suits.suit(physicalSuit)];
  }

  long drawnMask() {
    int drawn = observation.drawnTile();
    return drawn < 0 ? 0L : Tiles.bit(drawn);
  }

  /**
   * 手の打牌に誰もロンしなかったら起きる途中流局を返す。判断の時点の記録に、その打牌を足した局面でルールの判定に尋ねる。
   *
   * @param chosen 手
   * @param discard その手で打つ牌の手（打牌の無い手は null。チー・ポンは鳴いた後の打牌）
   * @return 途中流局。打牌が無いか、起きなければ null
   */
  AbortiveDraw abortIfPassed(Action chosen, Action discard) {
    if (discard == null) {
      return null;
    }
    Observation o = observation;
    int broken = interruptions + (discard == chosen ? 0 : 1);
    // 途切れていなければ、記録のイベントは全て打牌
    int discards = broken == 0 ? o.events() + 1 : 0;
    if (discards == seatCount) {
      firstDiscards[0] = discard.tile();
      for (int e = 0; e < o.events(); e++) {
        firstDiscards[o.eventAuthor(e)] = o.discardTile(e);
      }
    }
    return AbortiveDraw.afterDiscard(
        variant,
        broken,
        discards,
        firstDiscards,
        chosen.type() == Action.Type.RIICHI_DAHAI,
        otherRiichi,
        kans,
        mostKans);
  }

  void yakuhai(InputColumn column) {
    int roundWind = observation.roundWindTile();
    for (int seat = 0; seat < seatCount; seat++) {
      int seatWind = PublicSeatFacts.seatWindTile(observation, seat);
      for (int honor = Tiles.TON; honor < Tiles.KINDS; honor++) {
        int han = SetYaku.yakuhaiHan(honor, seatWind, roundWind);
        if (han != 0) column.count(token(honor), seat, han);
      }
    }
  }

  /** 各席の面子にある物理牌を正準の位置に写し、抜き北の枚数を上位ビットに置く。 */
  void melds(InputColumn column) {
    for (int seat = 0; seat < seatCount; seat++) {
      long chi = 0;
      long pon = 0;
      long kan = 0;
      for (int index = 0; index < seatFacts.meldCount(seat); index++) {
        var meld = seatFacts.meld(seat, index);
        switch (meld.type()) {
          case CHI -> chi |= meld.kinds();
          case PON -> pon |= meld.kinds();
          case ANKAN, DAIMINKAN, KAKAN -> kan |= meld.kinds();
        }
      }
      for (int token = 0; token < tileCount; token++) {
        int kind = physicalOf[token];
        int value = (int) ((chi >>> kind & 1) | (pon >>> kind & 1) << 1 | (kan >>> kind & 1) << 2);
        if (nuki && kind == Tiles.PEI) value |= observation.nuki(seat) << MELD_KIND_BITS;
        column.count(token, seat, value);
      }
    }
  }

  private static final TileSafety.Safety[] SAFETIES = TileSafety.Safety.values();

  void safety(InputColumn column, int first) {
    for (int seat = 1; seat < seatCount; seat++) {
      for (var grade : SAFETIES) {
        column.values(this, first, seat - 1, grade, safety.mask(seat, grade));
      }
    }
  }

  /** 各相手の手が変わってから通った牌を書く。 */
  void passedSinceChange(InputColumn column) {
    for (int seat = 1; seat < seatCount; seat++) {
      column.flags(this, seat - 1, reading.passedSinceChange(seat));
    }
  }
}
