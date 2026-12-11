import * as THREE from "three";
import {
  isOnTable,
  LAYOUT_OF,
  SCENARIO_PANEL,
  SMALL_SCENARIO_PANEL,
  type ScenarioPlace,
  type ScreenForm,
} from "../../screen/screenForm.ts";
import type { Composition } from "./composition.ts";
import {
  fitCandidates,
  NAME_TAGS,
  slideAlongEdge,
  TAG_CLEARANCE,
  TAG_EDGE,
  type NameTagRules,
  type TagBox,
} from "./nameTags.ts";
import {
  local,
  projectPoint,
  screenBounds,
  screenExtent,
  tableDimensions,
  type OpponentSlot,
  type ScreenRect,
} from "./projection.ts";
import type { TableScene } from "./scene.ts";
import { HAND_TILE_REACH, TILE_BASE_Z, TILE_DEPTH } from "./tableMetrics.ts";
import {
  layoutOwnRow,
  nukiTilePosition,
  placedRowExtent,
  placeOpponentRow,
  PLAYER_ROW_CENTER,
  riverSlot,
  type RowSlot,
} from "./tileLayout.ts";
import type { SeatSlot, TableHost } from "./types.ts";

/** 1 人が抜ける北の数の上限（北の牌の数）。 */
const NUKI_LIMIT = 4;
/**
 * 名札が避ける、1 人の河に並ぶ牌の数。3 段目に 12 枚（1 段の 2 倍）並ぶ所まで避ける。流局まで行く局でも、1 人の河は
 * 20 枚ほどまでで、これより長くなることはまず無い。
 */
const LONGEST_RIVER = 24;
/** 名札が避ける、他家の副露の無い列を置くいつもの所を、いくつの矩形に区切るか。 */
const USUAL_PIECES = 12;
/** 名札を列の外側の辺に沿ってずらす 1 歩（部品の縮尺が 1 のときの px）。 */
const SLIDE_STEP = 1;
/** 名札を置く順。見ている席の名札を先に置き、ほかの席の名札はその残りから選ぶ。 */
const PLACEMENT_ORDER = ["south", "north", "west", "east"] as const;
/**
 * 名札を留める端。名札の、手牌の始まる端に揃える側か列に近い側の端で、名前の長さで名札の幅が変わっても、その端は
 * 動かない。
 */
const ANCHOR: Readonly<Record<SeatSlot, "left" | "right">> = {
  south: "left",
  north: "right",
  west: "right",
  east: "left",
};

/** 2 つの矩形が、間を gap より狭くして並んでいるか。 */
const intersects = (a: ScreenRect, b: ScreenRect, gap: number) =>
  a.x < b.x + b.w + gap &&
  a.x + a.w > b.x - gap &&
  a.y < b.y + b.h + gap &&
  a.y + a.h > b.y - gap;
const overlap = (a: ScreenRect, b: ScreenRect) =>
  Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) *
  Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));

export interface Labels {
  /**
   * 名札を置き、候補欄の上端を決める。名札は、画面の形か、名前と「リーチ」の文字の幅か、ドラ表示の大きさが変わった
   * ときだけ置き直す。局面ごとに動かさない。
   *
   * @param width 卓の幅（px）
   * @param height 卓の高さ（px）
   * @param uiScale 部品と間隔の縮尺
   * @param handTop 手前の手牌の上端（px）
   * @param slots 画面に合わせた他家の席ごとの範囲
   * @param scenarioPlace もしもの操作を出す所と形。卓の右上（ドラ表示と左右対称の所）に開く形では、閉じている間も
   *   その場所を空けておく
   */
  update(
    width: number,
    height: number,
    form: ScreenForm,
    uiScale: number,
    handTop: number,
    slots: Readonly<Record<OpponentSlot, RowSlot>>,
    scenarioPlace: ScenarioPlace,
  ): void;
  /**
   * 横長の形で、上家と下家の名札が列の外の端から要る幅（px）。名前を切った名札の幅に、列との間と画面の端との間を
   * 足した、2 つの席の大きいほう。縦の形と、名札を置かない席は 0。
   *
   * @param uiScale 部品と間隔の縮尺
   */
  sideTagRoom(form: ScreenForm, uiScale: number): number;
}

/** 名札の、名前を切ったときの幅。風と名前の 3 文字は残す。幅の決まった名札はその幅。 */
function shortestWidth(el: HTMLElement, box: TagBox): number {
  if (box.width !== null) return box.width;
  const name = el.querySelector<HTMLElement>(".em-player-name");
  if (!name) return el.offsetWidth;
  // 名札の名前の外の幅に、名前の 3 文字（名前が短ければ名前の幅）を足す。名前が切られていても同じ幅になる。
  return (
    el.offsetWidth -
    name.offsetWidth +
    Math.min(name.scrollWidth, 3 * parseFloat(getComputedStyle(name).fontSize))
  );
}

export function createLabels(
  host: TableHost,
  tableScene: TableScene,
  composition: Composition,
): Labels {
  const { camera, handCamera } = tableScene;
  const { handEnvelope, rowWidth } = composition;
  const { board, device, dora: doraElement, playerLabels } = host;
  const vector = new THREE.Vector3();
  let width = 0,
    height = 0,
    form: ScreenForm = "sidebar",
    placed = "",
    rowSlots: Readonly<Record<OpponentSlot, RowSlot>> | null = null;
  /** DOM の要素が卓の左上から見てどこにあるか。 */
  const domBox = (el: Element): ScreenRect => {
    const b = el.getBoundingClientRect(),
      hostRect = board.getBoundingClientRect();
    return {
      x: b.x - hostRect.x,
      y: b.y - hostRect.y,
      w: b.width,
      h: b.height,
    };
  };
  /** 席から見た箱（幅 w・奥行き h・高さ d、中心が x・y、底が z）が画面に映る範囲。 */
  function projectedBox(
    w: number,
    h: number,
    d: number,
    seat: SeatSlot,
    x: number,
    y: number,
    z: number,
  ): ScreenRect {
    function* corners() {
      for (const dx of [-w / 2, w / 2])
        for (const dy of [-h / 2, h / 2])
          for (const dz of [0, d]) {
            const q = local(seat, x + dx, y + dy);
            yield projectPoint(
              vector.set(q.x, q.y, z + dz),
              camera,
              width,
              height,
            );
          }
    }
    const { left, top, right, bottom } = screenExtent(corners());
    return { x: left, y: top, w: right - left, h: bottom - top };
  }
  /** 他家の席の、副露の無い列をいつもの所に置いたときの範囲（席から見た x）。 */
  const usualRow = (seat: OpponentSlot, scale: number) =>
    placedRowExtent(placeOpponentRow([], rowSlots![seat], scale), []);
  /**
   * 手前の手牌の牌の範囲。左の端は手牌の最初の牌の左の端、下の端は牌の下の端（立てた手牌の下の辺か、表に寝かせた
   * 副露の牌の手前の辺の、手前に出るほう）。
   */
  function ownTiles(): ScreenRect & { readonly start: number } {
    const envelope = screenBounds([handEnvelope], handCamera, width, height),
      reach = -Math.max(HAND_TILE_REACH, 2 / 3),
      foot = projectPoint(
        vector.set(PLAYER_ROW_CENTER, reach, TILE_BASE_Z),
        handCamera,
        width,
        height,
      ),
      start = projectPoint(
        vector.set(
          layoutOwnRow([], rowWidth).handLeft - 0.5,
          reach,
          TILE_BASE_Z,
        ),
        handCamera,
        width,
        height,
      );
    return {
      x: envelope.x,
      y: envelope.y,
      w: envelope.w,
      h: foot.y - envelope.y,
      start: start.x,
    };
  }
  /**
   * 名札が避ける牌の場所。局面によらず、他家の副露の無い列を置くいつもの所と、河とツモ枠が最も広がったときの範囲で
   * 取る。三人打ちの空いた席の場所は避けない。
   *
   * @param own 手前の手牌の牌の範囲
   */
  function tileAreas(own: ScreenRect): ScreenRect[] {
    const dimensions = tableDimensions(LAYOUT_OF[form]),
      areas: ScreenRect[] = [own],
      seated = (seat: SeatSlot) => !playerLabels[seat].hidden,
      threePlayers = !PLACEMENT_ORDER.every(seated);
    // 他家の列は斜めに映り、列全体を囲む矩形は牌の無い卓面まで覆うので、USUAL_PIECES に区切った矩形で避ける。区切り
    // ごとに、表を上に寝かせた牌（広く低い）と、伏せて立てた牌（細く高い）の 2 つの箱を取る。
    const s = dimensions.opponentScale,
      shapes = [
        [(4 / 3) * s, TILE_DEPTH * s],
        [TILE_DEPTH * s, (4 / 3) * s],
      ] as const;
    for (const seat of (["north", "west", "east"] as const).filter(seated)) {
      const { left, right } = usualRow(seat, s),
        piece = (right - left) / USUAL_PIECES;
      for (let i = 0; i < USUAL_PIECES; i++)
        for (const [across, tall] of shapes)
          areas.push(
            projectedBox(
              piece,
              across,
              tall,
              seat,
              left + (i + 0.5) * piece,
              -dimensions.opponentRadius,
              TILE_BASE_Z,
            ),
          );
    }
    for (const seat of (["south", "east", "north", "west"] as const).filter(
      seated,
    )) {
      // 立直の宣言牌を横に置いた段では、その牌と後の牌が牌の幅の 1/3 だけ段の先へ伸びる。どの牌が横になっても
      // 避けられるよう、どの牌も幅を 4/3 倍にし、段の先へ幅の 1/6 ずらした箱で取る。
      for (let i = 0; i < LONGEST_RIVER; i++) {
        const { row, column } = riverSlot(i);
        areas.push(
          projectedBox(
            (dimensions.riverWidth * 4) / 3,
            (dimensions.riverWidth * 4) / 3,
            TILE_DEPTH,
            seat,
            dimensions.riverStart +
              column * dimensions.pitchX +
              dimensions.riverWidth / 6,
            -dimensions.riverRadius - row * dimensions.pitchY,
            TILE_BASE_Z,
          ),
        );
      }
      // 三人打ちでは、抜いた北の置き場も、北が全部抜かれたときの範囲で避ける。河の 3 段目が伸びて北が右へずれた所は、
      // 上の河の牌の箱が覆う。
      if (threePlayers)
        for (let i = 0; i < NUKI_LIMIT; i++) {
          const nuki = nukiTilePosition(i, 0, dimensions);
          areas.push(
            projectedBox(
              dimensions.riverWidth,
              (dimensions.riverWidth * 4) / 3,
              TILE_DEPTH,
              seat,
              nuki.x,
              nuki.y,
              TILE_BASE_Z,
            ),
          );
        }
    }
    return areas;
  }
  /**
   * 席の名札を列の外側に置き、列の持ち主から見て右へ offset（px）ずらした矩形を返す関数。他家の名札は副露の無い列を
   * 置くいつもの所の真ん中に、自家の名札は手牌の最初の牌の左の端に揃える。矩形は名札そのもので、その上の「リーチ」の
   * 文字は含めない。上家と下家の名札は、列の外の端から画面の端までに名札の幅が収まらなければ、名前を切って min の幅
   * まで縮める。
   *
   * @param tag 名札の幅・高さ・名前を切ったときの幅の下限と、その上の「リーチ」の文字の高さ
   * @param gap 列の外の端と、名札と「リーチ」の文字を合わせた矩形の間
   * @param bounds 名札を置ける左右の範囲
   */
  function edgeOf(
    seat: SeatSlot,
    tag: {
      readonly w: number;
      readonly min: number;
      readonly h: number;
      readonly riichi: number;
    },
    gap: number,
    bounds: { readonly left: number; readonly right: number },
    own: ScreenRect & { readonly start: number },
  ): (offset: number) => ScreenRect {
    const size = { w: tag.w, h: tag.h };
    // 自家: 手牌の下に、最初の牌の左の端に揃える。
    if (seat === "south")
      return (offset) => ({
        x: own.start + offset,
        y: own.y + own.h + gap + tag.riichi,
        ...size,
      });
    const dimensions = tableDimensions(LAYOUT_OF[form]),
      s = dimensions.opponentScale,
      R = dimensions.opponentRadius,
      slot = rowSlots![seat],
      start = usualRow(seat, s).left;
    /** 席から見た x から牌 1 枚分の、牌の箱（奥行き depth・高さ tall、牌の幅を掛ける前の長さ）が画面に映る範囲。 */
    const box = (x: number, depth: number, tall: number) =>
      projectedBox(s, depth * s, tall * s, seat, x + s / 2, -R, TILE_BASE_Z);
    /**
     * 席から見た x から牌 1 枚分に入りうる牌の箱。手牌の始まる端から 2 枚（手牌の最初の牌と、副露が 4 つのときの
     * ツモ牌）には立てた牌だけが入る。その先には副露の表に寝かせた牌も入る。
     */
    const boxesAt = (x: number) =>
      x >= start - 1e-9 && x + s <= start + 2 * s + 1e-9
        ? [box(x, TILE_DEPTH, 4 / 3)]
        : [box(x, TILE_DEPTH, 4 / 3), box(x, 4 / 3, TILE_DEPTH)];
    const usual = usualRow(seat, s),
      middle = box((usual.left + usual.right) / 2 - s / 2, TILE_DEPTH, 4 / 3);
    // 列は斜めに映るので、名札の範囲に入る所の列の外の端に合わせる。列の外の端は、手牌の始まる端から牌の半分ずつの
    // 箱で取る。列の両端の先は、列の線を延ばした先の箱で取る。
    const along: ScreenRect[] = [];
    for (let x = start; x <= slot.right + 8 * s; x += s / 2)
      along.push(...boxesAt(x));
    for (let x = start - s / 2; x >= slot.left - 8 * s; x -= s / 2)
      along.push(...boxesAt(x));
    /** 名札の範囲 r（対面は左右、上家と下家は上下）に入る所の、列の外の端。 */
    const outer = (r: ScreenRect) => {
      const near = along.filter((b) =>
          seat === "north"
            ? b.x < r.x + r.w && b.x + b.w > r.x
            : b.y < r.y + r.h && b.y + b.h > r.y,
        ),
        boxes = near.length > 0 ? near : along;
      return seat === "north"
        ? Math.min(...boxes.map((b) => b.y))
        : seat === "west"
          ? Math.min(...boxes.map((b) => b.x))
          : Math.max(...boxes.map((b) => b.x + b.w));
    };
    // 対面: 列の上の真ん中。
    if (seat === "north")
      return (offset) => {
        const x = middle.x + middle.w / 2 - tag.w / 2 - offset;
        return {
          x,
          y: outer({ x, y: 0, w: tag.w, h: 0 }) - gap - tag.h,
          ...size,
        };
      };
    /** 名札と、その上の「リーチ」の文字の上下の範囲。 */
    const span = (y: number) => ({
      x: 0,
      y: y - tag.riichi,
      w: 0,
      h: tag.h + tag.riichi,
    });
    /** 幅 room に収まる名札の幅。名前を切っても下限に足りなければ、元の幅（収まらない）。 */
    const fitted = (room: number) =>
      room >= tag.min ? Math.min(tag.w, room) : tag.w;
    // 上家: 列の左の真ん中。
    if (seat === "west")
      return (offset) => {
        const y = middle.y + middle.h / 2 - tag.h / 2 + offset,
          right = outer(span(y)) - gap,
          w = fitted(right - bounds.left);
        return { x: right - w, y, w, h: tag.h };
      };
    // 下家: 列の右の真ん中。
    return (offset) => {
      const y = middle.y + middle.h / 2 - tag.h / 2 - offset,
        left = outer(span(y)) + gap;
      return { x: left, y, w: fitted(bounds.right - left), h: tag.h };
    };
  }
  /**
   * 名札を置ける左右の範囲（卓の左上から、px）。卓の枠の外でも画面に見えている所に置ける: 画面の左の端から、右は
   * Sidebar の欄の左の端（欄の無い形では画面の右の端）まで。
   */
  function visibleSpan() {
    const b = board.getBoundingClientRect(),
      d = device.getBoundingClientRect(),
      sidebar = device.hasAttribute("data-sidebar")
        ? parseFloat(device.style.getPropertyValue("--em-sidebar")) || 0
        : 0;
    return {
      left: -b.left,
      right: Math.min(window.innerWidth, d.right) - sidebar - b.left,
    };
  }
  function layoutPlayerLabels(
    rules: NameTagRules,
    uiScale: number,
    scenarioPlace: ScenarioPlace,
  ) {
    const visible = visibleSpan();
    const own = ownTiles();
    const blocked = tileAreas(own);
    const dora = domBox(doraElement);
    blocked.push(dora);
    if (isOnTable(scenarioPlace)) {
      // もしもの欄は、ドラ表示と同じ高さの所に、卓の絵の右の端から --em-hud-inset（ドラ表示を画面の左の端から離す
      // 長さ）だけ離して開く。卓の絵は、枠の右に余る幅（Sidebar では --em-frame-gap、Modern では --em-frame-right）の
      // 分だけ卓の右の端の先まで続く。ドラ表示の小さい枠では、欄のほうが大きい。
      const length = (name: string) =>
          parseFloat(device.style.getPropertyValue(name)),
        inset = length("--em-hud-inset"),
        right =
          width +
          (length("--em-frame-right") || 0) +
          (length("--em-frame-gap") || 0),
        small = scenarioPlace === "tableSmall",
        w = Math.max(
          dora.w,
          small ? SMALL_SCENARIO_PANEL.minWidth : SCENARIO_PANEL.minWidth,
        ),
        h = Math.max(
          dora.h,
          SCENARIO_PANEL.height *
            (small
              ? SMALL_SCENARIO_PANEL.scale
              : Math.max(SCENARIO_PANEL.minimumScale, uiScale)),
        );
      blocked.push({
        x: right - (Number.isNaN(inset) ? dora.x : inset) - w,
        y: dora.y,
        w,
        h,
      });
    }
    for (const element of host.controls) blocked.push(domBox(element));
    // 三人打ちの空いた席の名札は置かない。
    for (const seat of PLACEMENT_ORDER) {
      const el = playerLabels[seat];
      if (el.hidden) continue;
      const box = rules.size(seat, uiScale);
      el.style.width = "";
      el.style.height = box.height + "px";
      const natural = box.width ?? el.offsetWidth;
      const tag = {
        w: natural,
        min: shortestWidth(el, box),
        h: box.height,
        riichi: box.riichi,
      };
      // 名札の左に出す「リーチ」の文字の幅と、名札との間（立直していないときも、見えない文字で測る）。
      const riichiText = el.querySelector<HTMLElement>(".em-player-riichi"),
        beside =
          box.beside && riichiText
            ? riichiText.offsetWidth +
              parseFloat(getComputedStyle(riichiText).marginRight)
            : 0;
      /** 名札と、その上か左の「リーチ」の文字が出る所を合わせた矩形。 */
      const withRiichi = (p: ScreenRect): ScreenRect => ({
        x: p.x - beside,
        y: p.y - box.riichi,
        w: p.w + beside,
        h: p.h + box.riichi,
      });
      // 名札を置ける所は、左右は見えている範囲の端から box.edge、上下は卓の上下の端から TAG_EDGE の内（0.5px の誤差は
      // 許す）。
      const bounds = {
        left: visible.left + box.edge,
        right: visible.right - box.edge,
      };
      const inside: ScreenRect = {
        x: bounds.left - 0.5,
        y: TAG_EDGE * uiScale - 0.5,
        w: bounds.right - bounds.left + 1,
        h: height - 2 * TAG_EDGE * uiScale + 1,
      };
      const fits = (p: ScreenRect) => {
        const r = withRiichi(p);
        return (
          r.x >= inside.x &&
          r.y >= inside.y &&
          r.x + r.w <= inside.x + inside.w &&
          r.y + r.h <= inside.y + inside.h
        );
      };
      const outside = (p: ScreenRect) => {
        const r = withRiichi(p);
        return fits(p) ? 0 : r.w * r.h - overlap(r, inside);
      };
      const clear = (p: ScreenRect) =>
        fits(p) &&
        !blocked.some((r) =>
          intersects(withRiichi(p), r, TAG_CLEARANCE * uiScale),
        );
      const slide = (w: number) =>
        slideAlongEdge(
          edgeOf(seat, { ...tag, w }, rules.gap * uiScale, bounds, own),
          clear,
          (p) =>
            outside(p) +
            blocked.reduce((sum, r) => sum + overlap(withRiichi(p), r), 0),
          SLIDE_STEP * uiScale,
          Math.max(width, height),
        );
      // 名前の長さの名札が辺のどこにも空いていなければ、名前を切った幅（風と名前の 3 文字）で探し直す。
      const full = slide(tag.w),
        chosen = clear(full) || tag.min >= tag.w ? full : slide(tag.min);
      // 名前を切った名札と、幅の決まった名札は、幅を指定する。
      if (box.width !== null || chosen.w < natural)
        el.style.width = chosen.w + "px";
      const right = ANCHOR[seat] === "right";
      el.style.left = right ? "auto" : chosen.x + "px";
      el.style.right = right ? width - chosen.x - chosen.w + "px" : "auto";
      el.style.top = chosen.y + "px";
      blocked.push(withRiichi(chosen));
    }
  }
  /**
   * 卓の左に重ねる候補欄の上端を決める。上位に入らなかった実際の選択まで並べた欄が収まらなければ、欄に data-tight を
   * 付けて 3 番目の候補を外す。卓の投影は動かさない。
   */
  function placeCandidates(rules: NameTagRules, uiScale: number) {
    if (rules.candidatesTop === null) return;
    const column = host.candidates(),
      tag = domBox(playerLabels.west),
      label = domBox(playerLabels.south),
      text = playerLabels.south.querySelector(".em-player-riichi"),
      riichi = text ? domBox(text) : label,
      // 自家の名札と、その左の「リーチ」の文字（立直していないときも見えない文字が占める所）を合わせた矩形。
      own = {
        x: Math.min(label.x, riichi.x),
        y: Math.min(label.y, riichi.y),
        w:
          Math.max(label.x + label.w, riichi.x + riichi.w) -
          Math.min(label.x, riichi.x),
      };
    // 自家の名札（「リーチ」の文字を含む）が欄の幅の下にあれば、欄をその上までに収める。
    const under =
      column !== null &&
      !playerLabels.south.hidden &&
      own.x < domBox(column).x + domBox(column).w &&
      own.x + own.w > domBox(column).x;
    const { top, tight } = fitCandidates(
      rules.candidatesTop,
      {
        height,
        bottom: under ? own.y : height,
        tagBottom: tag.y + tag.h,
        scale: uiScale,
      },
      (squeezed) => {
        if (!column) return 0;
        column.toggleAttribute("data-tight", squeezed);
        return column.offsetHeight;
      },
      column?.querySelector(".is-yielding") != null,
    );
    column?.toggleAttribute("data-tight", tight);
    device.style.setProperty("--em-action-candidates-top", top + "px");
  }
  return {
    update(w, h, nextForm, uiScale, handTop, slots, scenarioPlace) {
      width = w;
      height = h;
      form = nextForm;
      rowSlots = slots;
      const rules = NAME_TAGS[form];
      // 名札は、画面の形か、名前と「リーチ」の文字の幅（字の読み込みで変わる）か、ドラ表示の大きさ（もしもの欄の場所が
      // 決まる）が変わったときだけ置き直す。局面ごとに動かさない。
      const dora = domBox(doraElement);
      const key = [
        w,
        h,
        form,
        uiScale,
        handTop,
        scenarioPlace,
        ...(["east", "north", "west"] as const).map(
          (seat) =>
            `${slots[seat].left.toFixed(3)}:${slots[seat].right.toFixed(3)}`,
        ),
        [dora.x, dora.y, dora.w, dora.h].map((v) => v.toFixed(1)).join(":"),
        Object.values(visibleSpan())
          .map((v) => v.toFixed(1))
          .join(":"),
        ...Object.values(playerLabels).map((el) => {
          const name = el.querySelector(".em-player-name"),
            riichi = el.querySelector<HTMLElement>(".em-player-riichi");
          return `${el.hidden}:${name?.textContent ?? ""}:${name?.scrollWidth ?? 0}:${riichi?.offsetWidth ?? 0}`;
        }),
      ].join("|");
      if (key !== placed) {
        placed = key;
        layoutPlayerLabels(rules, uiScale, scenarioPlace);
      }
      placeCandidates(rules, uiScale);
    },
    sideTagRoom(nextForm, uiScale) {
      if (LAYOUT_OF[nextForm] !== "desktop") return 0;
      const rules = NAME_TAGS[nextForm];
      return Math.max(
        0,
        ...(["west", "east"] as const).map((seat) => {
          const el = playerLabels[seat];
          if (el.hidden) return 0;
          const box = rules.size(seat, uiScale);
          return shortestWidth(el, box) + rules.gap * uiScale + box.edge;
        }),
      );
    },
  };
}
