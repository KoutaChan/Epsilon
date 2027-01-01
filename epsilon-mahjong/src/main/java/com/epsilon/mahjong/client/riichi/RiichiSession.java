package com.epsilon.mahjong.client.riichi;

import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.action.Action.TileSelection;
import com.epsilon.mahjong.action.Action.Type;
import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.client.Decider;
import com.epsilon.mahjong.client.LiveTable;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Face;
import com.epsilon.mahjong.tile.TileSet;
import com.epsilon.mahjong.tile.Tiles;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import java.util.function.IntPredicate;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * RiichiLab の 1 つの接続での対局。サーバの JSON のメッセージを受け、観測に入った mjai のイベントを LiveTable に書く。
 * 行動を求められたら、Decider が選んだ手を返す。席は起家を 0 とする絶対席で、mjai と同じ。席の数・牌の組・局の番号と親は、
 * 渡したルールに従う。三人打ちでは、北抜き（mjai の {@code kita}）を受けて卓に書き、北抜きを求められたら選べる手に入れる。
 *
 * <p>合法手は、エンジンの合法手のうち、要求の {@code _legal_actions} にある手に絞る。返すメッセージは、選んだ手に当たる
 * {@code possible_actions} の要素に、{@code request_id} と {@code actor} を足したもの。打牌には {@code tsumogiri} を、鳴き・
 * ロン・ツモには {@code target} も足す。立直では、まず宣言（{@code reach}）を返す。続く打牌の要求には、先に選んでおいた宣言牌を
 * Decider に聞かずに返す。前と同じか古い {@code request_id} の要求と、締め切りを過ぎた要求には答えない。
 *
 * <p>mjai の牌は表記だけなので、物理 id はこちらで割り当てる。自分の手に入る牌は、同じ表記のうちまだ持っていない最初の 1 枚にする
 * （赤の 5 は、同じ種類の 4 枚のうち番号 0 の牌）。ほかの牌は、同じ表記の最初の 1 枚にする。
 *
 * <p>RiichiLab の和了のイベントは、点の移動と裏ドラしか持たない（役・翻・符が無い）。局の結果を RoundResult にできないので、
 * こちらの精算との照らし合わせはしない。局は、いつもサーバの卓から始める。同時に使えるスレッドは 1 つだけ。
 */
public final class RiichiSession {

  private static final Logger log = LoggerFactory.getLogger(RiichiSession.class);

  /** 読めない項目のエラーメッセージ。届いた値は載せない。 */
  private static final String INVALID_FIELD = "Invalid RiichiLab message field";

  /**
   * 行動の種類。{@code _legal_actions} の {@code action_type} と、それに当たる mjai の {@code type}
   * （{@code possible_actions} で使う）を持つ。
   */
  private enum Legal {
    DISCARD("Discard", "dahai"),
    CHI("Chi", "chi"),
    PON("Pon", "pon"),
    DAIMINKAN("Daiminkan", "daiminkan"),
    ANKAN("Ankan", "ankan"),
    KAKAN("Kakan", "kakan"),
    RIICHI("Riichi", "reach"),
    TSUMO("Tsumo", "hora"),
    RON("Ron", "hora"),
    PASS("Pass", "none"),
    KYUSHU_KYUHAI("KyushuKyuhai", "ryukyoku"),
    KITA("Kita", "kita");

    private final String actionType;
    private final String mjai;

    Legal(String actionType, String mjai) {
      this.actionType = actionType;
      this.mjai = mjai;
    }

    static Legal parse(String actionType) {
      for (Legal legal : values()) {
        if (legal.actionType.equals(actionType)) {
          return legal;
        }
      }
      throw new IllegalArgumentException("Unknown RiichiLab action");
    }
  }

  /** {@code action_ack} の {@code status}。サーバが送る値は、名前を小文字にしたもの。 */
  private enum Receipt {
    ACCEPTED,
    DEFAULTED,
    STALE,
    REJECTED,
    UNPARSEABLE;

    static Receipt parse(String text) {
      for (Receipt receipt : values()) {
        if (receipt.name().equalsIgnoreCase(text)) {
          return receipt;
        }
      }
      throw new IllegalArgumentException("Unknown RiichiLab action status");
    }
  }

  /** {@code end_game} が届いても、自分の席と全員の点がそろわなければ切断として扱う。 */
  private enum GameEnd {
    PENDING,
    COMPLETED,
    INTERRUPTED
  }

  /** 立直の宣言を送った要求の番号と、続く打牌の要求で使う手。受け付けは action_ack か自分の reach で分かる。 */
  private record Declaration(long requestId, int code, boolean accepted) {

    Declaration accept() {
      return new Declaration(requestId, code, true);
    }

    /** 宣言牌は通常の打牌として返す。赤とツモ切りの選択は宣言のときのまま。 */
    int discard() {
      if (!accepted) {
        throw new IllegalStateException(
            "RiichiLab asks for the riichi discard before accepting the declaration");
      }
      Action riichi = Action.of(code);
      return Action.discard(
          riichi.tile(), riichi.selection().red(), riichi.selection().tsumogiri(), false);
    }
  }

  private final Variant variant;
  private final Decider decider;
  private final boolean validation;
  private final TileSet set;

  /** 行動の番号 → 返す {@code possible_actions} の要素。要求のたびに作り直す。 */
  private final Map<Integer, JsonObject> wires = new LinkedHashMap<>();

  private LiveTable live;
  private int seat = TurnEvent.NONE;
  private long requestId = -1;
  private GameEnd gameEnd = GameEnd.PENDING;
  private Boolean validationPassed;

  /** いまの要求で立直の宣言を出せるなら、その {@code possible_actions} の要素。出せなければ null。 */
  private JsonObject reachWire;

  /** 次の要求で宣言牌を返す立直。自分の打牌が既に観測にあれば破棄する。 */
  private Declaration pending;

  /**
   * @param variant 打つルール（四人打ちか三人打ちか）
   * @param decider 手を選ぶもの
   * @param validation 検証の接続なら true。検証の接続は {@code validation_result} が届くまで続く
   */
  public RiichiSession(Variant variant, Decider decider, boolean validation) {
    this.variant = Objects.requireNonNull(variant, "variant");
    this.decider = Objects.requireNonNull(decider, "decider");
    this.validation = validation;
    this.set = variant.tiles();
  }

  /** 対局が始まって席が決まったなら true。 */
  public boolean started() {
    return seat != TurnEvent.NONE;
  }

  /** 対局が最後まで終わったなら true。 */
  public boolean completed() {
    return gameEnd == GameEnd.COMPLETED;
  }

  boolean interrupted() {
    return gameEnd == GameEnd.INTERRUPTED;
  }

  /** この接続でやることが終わったなら true。検証では結果を待つが、不完全な終局の後は待たない。 */
  public boolean ended() {
    return interrupted() || (validation ? validationPassed != null : completed());
  }

  public boolean validationPassed() {
    return Boolean.TRUE.equals(validationPassed);
  }

  /**
   * サーバのメッセージを 1 つ受ける。
   *
   * @param message サーバのメッセージ（JSON）
   * @param receivedNanos 受け取り始めた時刻（System.nanoTime の値）
   * @return 返すメッセージ。返すものが無ければ null
   * @throws IllegalArgumentException メッセージが読めないとき、またはサーバが手を拒んだとき
   * @throws IllegalStateException 観測が卓の進みと合わないとき
   */
  public String handle(String message, long receivedNanos) {
    return handle(parse(message), receivedNanos);
  }

  /** JSON の読み取りエラーには、受け取った本文やその一部が載ることがある。 */
  static JsonObject parse(String text) {
    try {
      return JsonParser.parseString(text).getAsJsonObject();
    } catch (JsonParseException | IllegalStateException failure) {
      throw new IllegalArgumentException("RiichiLab received a frame that is not a JSON object");
    }
  }

  String handle(JsonObject object, long receivedNanos) {
    try {
      return dispatch(object, receivedNanos);
    } catch (NumberFormatException | UnsupportedOperationException | ClassCastException failure) {
      throw new IllegalArgumentException(INVALID_FIELD);
    }
  }

  private String dispatch(JsonObject object, long receivedNanos) {
    String type = object.has("type") ? object.get("type").getAsString() : "";
    switch (type) {
      case "start_game" -> assignSeat(integer(object.get("id")));
      case "request_action" -> {
        return respond(object, receivedNanos);
      }
      case "action_ack" -> acknowledge(object);
      case "end_game" -> finish(object.get("scores"));
      case "validation_result" -> {
        validationPassed = object.get("passed").getAsBoolean();
        log.info("RiichiLab validation passed={}", validationPassed);
      }
      default -> log.debug("Ignoring an unknown RiichiLab message");
    }
    return null;
  }

  private void finish(JsonElement scores) {
    pending = null;
    int[] points = started() ? finalScores(scores) : null;
    if (points == null) {
      gameEnd = GameEnd.INTERRUPTED;
      return;
    }
    gameEnd = GameEnd.COMPLETED;
    log.info("RiichiLab game ends: scores={}", points);
  }

  /** 全席の点が整数でそろっていれば席の順で返す。欠けや端数があれば null。 */
  private int[] finalScores(JsonElement scores) {
    if (scores == null
        || !scores.isJsonArray()
        || scores.getAsJsonArray().size() != variant.seats()) {
      return null;
    }
    try {
      return integers(scores.getAsJsonArray());
    } catch (IllegalArgumentException invalid) {
      return null;
    }
  }

  private void assignSeat(int id) {
    if (id < 0 || id >= variant.seats() || seat != TurnEvent.NONE && seat != id) {
      throw new IllegalArgumentException(
          "RiichiLab assigns seat " + id + " to the player of seat " + seat);
    }
    if (seat == TurnEvent.NONE) {
      seat = id;
      log.info("RiichiLab {} game starts at seat {}", validation ? "validation" : "ranked", seat);
    }
  }

  private String respond(JsonObject message, long receivedNanos) {
    long id = number(message.get("request_id"), BigDecimal::longValueExact);
    if (id <= requestId) {
      return null;
    }
    // 締め切りまでの時間に端数があれば切り捨てる。
    long deadline =
        number(message.getAsJsonObject("time").get("deadline_ms"), BigDecimal::longValue);
    byte[] encoded = Base64.getDecoder().decode(message.get("observation").getAsString());
    JsonObject observation = parse(new String(encoded, StandardCharsets.UTF_8));
    assignSeat(integer(observation.get("player_id")));
    requestId = id;
    for (JsonElement event : observation.getAsJsonArray("events")) {
      apply(parse(event.getAsString()));
    }
    if (live == null) {
      throw new IllegalStateException("RiichiLab requests an action before start_kyoku");
    }
    // 宣言牌はこの要求だけで使う。締め切りを過ぎても次の要求には持ち越さない。
    Declaration declaration = pending;
    pending = null;
    if (expired(receivedNanos, deadline)) {
      return null;
    }
    offers(observation, message.getAsJsonArray("possible_actions"));
    int code = declaration == null ? choose() : declaration.discard();
    JsonObject wire = wireOf(code, id);
    if (expired(receivedNanos, deadline)) {
      return null;
    }
    String reply = encode(code, wire, id);
    if (code != LiveTable.NO_DECISION && Action.of(code).type() == Type.RIICHI_DAHAI) {
      pending = new Declaration(id, code, false);
    }
    return reply;
  }

  /**
   * エンジンの合法手のうち、サーバが出した手から Decider に選ばせる。サーバが出した手のうち、エンジンの合法手に無いものが
   * あれば警告を出す。
   */
  private int choose() {
    for (int offered : wires.keySet()) {
      if (!allows(offered)) {
        log.warn(
            "RiichiLab offers {} to seat {}, which the engine does not allow",
            Action.of(offered),
            seat);
      }
    }
    return live.decide(this::offered);
  }

  /**
   * サーバが出した手なら true。{@code possible_actions} に要素がある手と、立直の宣言を出せるときの立直の打牌を、サーバが
   * 出した手とみなす。
   */
  private boolean offered(int code) {
    return wires.containsKey(code)
        || reachWire != null && Action.of(code).type() == Type.RIICHI_DAHAI;
  }

  /**
   * 選んだ手に当たる {@code possible_actions} の要素を返す。立直の宣言なら {@code reach} の要素を返す。
   * 当たる要素が無いときは IllegalStateException を投げる。
   *
   * @param code 選んだ手の行動の番号。選ぶ手が無ければ {@code NO_DECISION} で、そのときは見送りの要素を返す
   * @param id 要求の番号
   */
  private JsonObject wireOf(int code, long id) {
    JsonObject wire;
    if (code == LiveTable.NO_DECISION) {
      wire = wires.get(Action.code(Type.PASS));
    } else if (Action.of(code).type() == Type.RIICHI_DAHAI) {
      wire = reachWire;
    } else {
      wire = wires.get(code);
    }
    if (wire == null) {
      throw new IllegalStateException(
          "RiichiLab request "
              + id
              + " offers seat "
              + seat
              + " no action for "
              + (code == LiveTable.NO_DECISION ? "a pass" : Action.of(code)));
    }
    return wire;
  }

  /**
   * 返すメッセージを作る。{@code possible_actions} の要素をコピーして、{@code request_id} と {@code actor} を足す。打牌
   * （立直の宣言の後に送る宣言牌を含む）なら {@code tsumogiri} を、鳴き・ロン・ツモなら {@code target} も足す。
   *
   * @param code 選んだ手の行動の番号。選ぶ手が無ければ {@code NO_DECISION}
   * @param wire 選んだ手に当たる {@code possible_actions} の要素
   * @param id 要求の番号
   */
  private String encode(int code, JsonObject wire, long id) {
    JsonObject reply = wire.deepCopy();
    reply.addProperty("request_id", id);
    reply.addProperty("actor", seat);
    if (code == LiveTable.NO_DECISION) {
      return reply.toString();
    }
    Action action = Action.of(code);
    switch (action.type()) {
      case DAHAI -> reply.addProperty("tsumogiri", action.selection().tsumogiri());
      case CHI, PON, DAIMINKAN, RON_AGARI -> reply.addProperty("target", live.view().last().seat());
      case TSUMO_AGARI -> reply.addProperty("target", seat);
      default -> {}
    }
    return reply.toString();
  }

  /**
   * 要求の {@code _legal_actions} を行動の番号に直し、それぞれに当たる {@code possible_actions} の要素を覚える。立直の宣言は
   * 別に覚える。
   */
  private void offers(JsonObject observation, JsonArray possible) {
    wires.clear();
    reachWire = null;
    JsonElement drawnTile = observation.get("drawn_tile");
    int drawn = drawnTile == null || drawnTile.isJsonNull() ? TurnEvent.NONE : integer(drawnTile);
    for (JsonElement value : observation.getAsJsonArray("_legal_actions")) {
      JsonObject raw = action(value);
      Legal legal = Legal.parse(raw.get("action_type").getAsString());
      JsonObject wire = match(legal, raw, possible, drawn);
      if (legal == Legal.RIICHI) {
        reachWire = wire;
      } else {
        wires.putIfAbsent(code(legal, raw, drawn), wire);
      }
    }
  }

  private static JsonObject action(JsonElement value) {
    if (!value.isJsonObject()) {
      throw new IllegalArgumentException("Invalid RiichiLab action");
    }
    return value.getAsJsonObject();
  }

  /** 自分の合法手にその手があれば true。 */
  private boolean allows(int code) {
    Decisions decisions = live.decisions();
    for (int index = 0; decisions.size() > 0 && index < decisions.legalCount(0); index++) {
      if (decisions.legal(0, index) == code) {
        return true;
      }
    }
    return false;
  }

  /** {@code _legal_actions} の要素を行動の番号に直す。要素の牌は 0〜135 の番号で、天鳳と同じ物理 id。 */
  private int code(Legal legal, JsonObject raw, int drawn) {
    int tile = raw.get("tile").isJsonNull() ? TurnEvent.NONE : integer(raw.get("tile"));
    int[] consumed = integers(raw.getAsJsonArray("consume_tiles"));
    return switch (legal) {
      case DISCARD -> Action.discard(Tiles.kind(tile), set.red(tile), tile == drawn, false);
      case CHI -> {
        int base = Tiles.kind(tile);
        for (int each : consumed) {
          base = Math.min(base, Tiles.kind(each));
        }
        yield Action.chi(base, Tiles.kind(tile), anyRed(consumed));
      }
      case PON ->
          Action.code(
              Type.PON,
              Tiles.kind(tile),
              anyRed(consumed) ? TileSelection.AKA : TileSelection.NON_AKA);
      case DAIMINKAN -> Action.code(Type.DAIMINKAN, Tiles.kind(tile), TileSelection.NOT_APPLICABLE);
      case ANKAN -> Action.code(Type.ANKAN, Tiles.kind(consumed[0]), TileSelection.NOT_APPLICABLE);
      case KAKAN -> Action.code(Type.KAKAN, Tiles.kind(tile), TileSelection.NOT_APPLICABLE);
      case TSUMO -> Action.code(Type.TSUMO_AGARI);
      case RON -> Action.code(Type.RON_AGARI);
      case PASS -> Action.code(Type.PASS);
      case KYUSHU_KYUHAI -> Action.code(Type.KYUSHU_KYUHAI);
      case KITA -> Action.code(Type.NUKI);
      case RIICHI -> throw new IllegalArgumentException("A riichi declaration names no discard");
    };
  }

  /**
   * {@code _legal_actions} の要素に当たる {@code possible_actions} の要素を返す。当たるのは、mjai の {@code type} が同じで、
   * {@code pai}・{@code consumed}・{@code tsumogiri} があればそれも一致する要素。見つからなければ IllegalArgumentException を
   * 投げる。
   */
  private JsonObject match(Legal legal, JsonObject raw, JsonArray possible, int drawn) {
    for (JsonElement value : possible) {
      JsonObject wire = action(value);
      if (!legal.mjai.equals(wire.get("type").getAsString())) {
        continue;
      }
      if (wire.has("pai")
          && !raw.get("tile").isJsonNull()
          && face(integer(raw.get("tile"))) != parseFace(wire.get("pai").getAsString())) {
        continue;
      }
      if (wire.has("consumed")
          && !sameFaces(
              integers(raw.getAsJsonArray("consume_tiles")), wire.getAsJsonArray("consumed"))) {
        continue;
      }
      if (legal == Legal.DISCARD
          && wire.has("tsumogiri")
          && wire.get("tsumogiri").getAsBoolean() != (integer(raw.get("tile")) == drawn)) {
        continue;
      }
      return wire;
    }
    throw new IllegalArgumentException(
        "RiichiLab offers " + legal + " without a matching possible action");
  }

  /** 観測に入った mjai のイベントを 1 つ卓に書く。 */
  private void apply(JsonObject event) {
    String type = event.get("type").getAsString();
    switch (type) {
      case "start_kyoku" -> startRound(event);
      case "tsumo" -> {
        int actor = integer(event.get("actor"));
        table()
            .draw(
                actor,
                actor == seat ? free(parseFace(event.get("pai").getAsString())) : TurnEvent.NONE);
      }
      case "dahai" -> {
        int actor = integer(event.get("actor"));
        table()
            .discard(
                actor,
                representative(parseFace(event.get("pai").getAsString())),
                event.get("tsumogiri").getAsBoolean());
        if (actor == seat) {
          pending = null;
        }
      }
      case "chi", "pon", "daiminkan" ->
          call(event, Meld.Type.valueOf(type.toUpperCase(Locale.ROOT)));
      case "ankan" ->
          table()
              .closedKan(
                  integer(event.get("actor")),
                  faces(event.getAsJsonArray("consumed")).get(0).kind());
      case "kakan" ->
          table()
              .addedKan(
                  integer(event.get("actor")), parseFace(event.get("pai").getAsString()).kind());
      case "kita" -> {
        int actor = integer(event.get("actor"));
        table()
            .nuki(
                actor,
                actor == seat ? held(parseFace(event.get("pai").getAsString())) : TurnEvent.NONE);
      }
      case "dora" ->
          table().dora(representative(parseFace(event.get("dora_marker").getAsString())));
      case "reach" -> {
        int actor = integer(event.get("actor"));
        table().declareRiichi(actor);
        if (actor == seat && pending != null) {
          pending = pending.accept();
        }
      }
      case "reach_accepted" -> table().acceptRiichi(integer(event.get("actor")));
      case "hora", "ryukyoku" -> log.info("RiichiLab round result: {}", type);
      default -> log.debug("Ignoring an unknown RiichiLab event");
    }
  }

  private void startRound(JsonObject event) {
    JsonArray hands = event.getAsJsonArray("tehais");
    int[] scores = integers(event.getAsJsonArray("scores"));
    if (hands.size() != variant.seats() || scores.length != variant.seats()) {
      throw new IllegalArgumentException(
          "RiichiLab plays " + hands.size() + " seats, not " + variant.seats());
    }
    int wind = parseFace(event.get("bakaze").getAsString()).kind() - Tiles.TON;
    int round = wind * variant.seats() + integer(event.get("kyoku")) - 1;
    RoundStart start =
        new RoundStart(
            variant, round, integer(event.get("honba")), integer(event.get("kyotaku")), scores);
    int dealer = integer(event.get("oya"));
    if (dealer != variant.dealer(round)) {
      throw new IllegalArgumentException("RiichiLab names dealer " + dealer + " in round " + round);
    }
    if (live == null) {
      live = new LiveTable(variant, seat, decider);
    }
    if (!hands.get(seat).isJsonArray()) {
      throw new IllegalArgumentException("Invalid RiichiLab starting hand");
    }
    List<Face> faces = faces(hands.get(seat).getAsJsonArray());
    int[] hand = new int[faces.size()];
    boolean[] dealt = new boolean[Tiles.PHYSICAL_IDS];
    for (int index = 0; index < hand.length; index++) {
      hand[index] = copy(faces.get(index), tile -> dealt[tile]);
      dealt[hand[index]] = true;
    }
    live.startRound(start, hand, representative(parseFace(event.get("dora_marker").getAsString())));
    pending = null;
    log.info("RiichiLab {} starts with this player at seat {}", start, seat);
  }

  private void call(JsonObject event, Meld.Type type) {
    int actor = integer(event.get("actor"));
    Meld meld =
        Meld.call(
            type,
            Meld.RelativeSource.of(actor, integer(event.get("target")), variant.seats()),
            parseFace(event.get("pai").getAsString()),
            faces(event.getAsJsonArray("consumed")));
    table().call(actor, meld.id());
  }

  private void acknowledge(JsonObject message) {
    long id = number(message.get("request_id"), BigDecimal::longValueExact);
    Receipt receipt = Receipt.parse(message.get("status").getAsString());
    log.info("RiichiLab receipt: request={} status={}", id, receipt);
    if (receipt == Receipt.REJECTED || receipt == Receipt.UNPARSEABLE) {
      throw new IllegalArgumentException("RiichiLab " + receipt + " request " + id);
    }
    if (pending != null && pending.requestId() == id) {
      pending = receipt == Receipt.ACCEPTED ? pending.accept() : null;
    }
  }

  private LiveTable table() {
    if (live == null) {
      throw new IllegalStateException("RiichiLab sends a round event before start_kyoku");
    }
    return live;
  }

  /** 自分の手に入る牌の物理 id。同じ表記のうち、まだ持っていない最初の 1 枚。 */
  private int free(Face face) {
    return copy(face, live.view()::holds);
  }

  /** 自分の手から抜く牌（北抜きの北）の物理 id。同じ表記のうち、持っている最初の 1 枚。 */
  private int held(Face face) {
    return copy(face, tile -> !live.view().holds(tile));
  }

  /** 自分の手に加わらない牌（打牌・表示牌）の物理 id。同じ表記の最初の 1 枚。 */
  private int representative(Face face) {
    return copy(face, tile -> false);
  }

  /**
   * 同じ表記の牌のうち、使われていない最初の 1 枚の物理 id を返す。無ければ IllegalArgumentException を投げる。
   *
   * @param taken 物理 id を受け、使われている牌なら true を返す条件
   */
  private int copy(Face face, IntPredicate taken) {
    for (int copy = 0; copy < Tiles.COPIES; copy++) {
      int tile = Tiles.physicalId(face.kind(), copy);
      if (set.contains(tile) && set.red(tile) == face.red() && !taken.test(tile)) {
        return tile;
      }
    }
    throw new IllegalArgumentException("No copy of " + face.mjai() + " is left for seat " + seat);
  }

  private Face face(int tile) {
    return Face.of(Tiles.kind(tile), set.red(tile));
  }

  private boolean anyRed(int[] tiles) {
    for (int tile : tiles) {
      if (set.red(tile)) {
        return true;
      }
    }
    return false;
  }

  /** 物理 id の列と表記の列が、順番を問わず同じ表記を同じ枚数ずつ持つなら true。 */
  private boolean sameFaces(int[] tiles, JsonArray names) {
    if (tiles.length != names.size()) {
      return false;
    }
    List<Face> left = new ArrayList<>(faces(names));
    for (int tile : tiles) {
      if (!left.remove(face(tile))) {
        return false;
      }
    }
    return true;
  }

  private static Face parseFace(String name) {
    try {
      return Face.parse(name);
    } catch (IllegalArgumentException failure) {
      throw new IllegalArgumentException("Unknown RiichiLab tile");
    }
  }

  private static List<Face> faces(JsonArray names) {
    List<Face> faces = new ArrayList<>();
    for (JsonElement name : names) {
      faces.add(parseFace(name.getAsString()));
    }
    return faces;
  }

  private static int[] integers(JsonArray values) {
    int[] integers = new int[values.size()];
    for (int index = 0; index < integers.length; index++) {
      integers[index] = integer(values.get(index));
    }
    return integers;
  }

  private static int integer(JsonElement value) {
    return number(value, BigDecimal::intValueExact);
  }

  /**
   * 必須の数を読む。項目が無いとき、数でないとき、read で読めないとき（整数で読む値の端数や桁あふれ）は、値を載せずに
   * IllegalArgumentException を投げる。
   */
  private static <T> T number(JsonElement value, Function<BigDecimal, T> read) {
    if (value != null && value.isJsonPrimitive() && value.getAsJsonPrimitive().isNumber()) {
      try {
        return read.apply(value.getAsBigDecimal());
      } catch (ArithmeticException | NumberFormatException unreadable) {
        // 項目が無いときと同じエラーにする。
      }
    }
    throw new IllegalArgumentException(INVALID_FIELD);
  }

  private static boolean expired(long receivedNanos, long deadlineMillis) {
    return TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - receivedNanos) >= deadlineMillis;
  }
}
