import { MathUtils, type PerspectiveCamera } from "three";
import { LAYOUT_OF, type ScreenForm } from "../../../layout/screenForm.ts";
import { DIMENSIONS, type OpponentDimensions } from "../geometry/dimensions.ts";
import { DRAW_LIFT, TILE_GLYPH } from "../geometry/metrics.ts";
import { PLAYER_ROW_MARGIN, type HandLine } from "../geometry/rows.ts";
import { TAG_CLEARANCE } from "../labels/rules.ts";
import { FRAMINGS } from "./framing.ts";
import { createHandRow } from "./handCamera.ts";
import {
  clipSlots,
  rowLineAt,
  rowMiddle,
  rowsMeet,
  type KeepOut,
} from "./rowView.ts";
import {
  aimTable,
  oppositeTileWidth,
  tableBoxes,
  tableExpansion,
} from "./tableCamera.ts";
import { screenRect, slideImage, type ScreenRect, type View } from "./view.ts";

/** 収める画面。長さは px。 */
export interface CompositionRequest {
  /** 卓の枠の大きさ。 */
  readonly width: number;
  readonly height: number;
  readonly form: ScreenForm;
  /** 部品と間隔の縮尺。 */
  readonly uiScale: number;
  readonly playbackHeight: number;
  /** ドラ表示（供託・本場を含む）の左の端と大きさ。牌はこの矩形に入れない。見えていなければ null。 */
  readonly hud: {
    readonly left: number;
    readonly width: number;
    readonly height: number;
  } | null;
  /** 上家と下家の名札の置き場。left・right は卓の枠の外に見えている幅、tag は列の外の端から名札が要る幅。 */
  readonly sides: {
    readonly left: number;
    readonly right: number;
    readonly tag: number;
  };
}

/** カメラを合わせた後の、各部の置き場。長さは px で、卓の枠の左上が原点。 */
export interface Composition {
  /** 手前の手牌。x・w は列を置く幅、y は牌の上の端、h は牌の下の端まで、start は最初の牌の左の端。 */
  readonly hand: ScreenRect & { readonly start: number };
  readonly playbackTop: number;
  /** 縦の画面の、卓の下の一覧の上の端。 */
  readonly reviewTop: number;
  readonly hudTop: number;
  /** ドラ表示の矩形。見えていなければ null。 */
  readonly hud: ScreenRect | null;
  /** ドラ表示に入る端を削った、他家の列を置ける範囲。 */
  readonly slots: OpponentDimensions["slots"];
  readonly handLine: HandLine;
  /** 卓を広げる倍率。 */
  readonly expansion: number;
}

/** 卓のカメラの、見る点からの初めの距離、遠ざける 1 回の距離、試す回数の上限。 */
const DISTANCE = { first: 18, step: 0.25, tries: 400 } as const;
/** 対面の牌が画面に映る幅の、手前の牌の幅に対する比。画面の形が違っても、手前と奥の釣り合いは同じに見える。 */
const OPPOSITE_TO_HAND = 0.42;
/** 手前の列の両端を、上家と下家の列の線を延ばした所から内に置く長さ（手前の牌の幅が 1）。 */
const SIDE_ROW_CLEARANCE = 0.5;
/** 列の線の内に収まりきらなくても残す、手前の牌面の字の幅（px。縮尺は掛けない）。 */
const READABLE_FACE = 18;
/** 卓が使える画面の幅の割合。残りの幅に、左右の席の名札を置く。 */
const TABLE_WIDTH_SHARE = 0.93;
/** 縦の画面で、手前の手牌の下の端から卓の下の一覧までの間（px）。 */
const REVIEW_GAP = 44;

function compose(
  camera: PerspectiveCamera,
  handCamera: PerspectiveCamera,
  span: number,
  request: CompositionRequest,
): Composition {
  const { width, height, form, uiScale, playbackHeight, hud, sides } = request,
    framing = FRAMINGS[form],
    dimensions = DIMENSIONS[LAYOUT_OF[form]],
    { opponents } = dimensions,
    table: View = { camera, width, height },
    hand: View = { camera: handCamera, width, height };
  camera.fov = framing.fov(width / uiScale);
  camera.aspect = handCamera.aspect = width / height;
  const handRow = createHandRow(hand, span),
    // 卓と一緒に動くドラ表示には、届く途中のツモ牌も入れない。
    boxes = tableBoxes(
      dimensions,
      framing.hudAboveTable === null ? 0 : DRAW_LIFT,
    ),
    top = framing.top * uiScale,
    gap = framing.gap(width / uiScale) * uiScale,
    barGap = framing.bar.gap * uiScale,
    barRoom = framing.bar.reserved ? barGap + playbackHeight : 0,
    tableRoom = Math.min(
      width * TABLE_WIDTH_SHARE,
      width - 2 * framing.side * uiScale,
    );

  /** 上家と下家の列の線の内に入る、手前の列のいちばん広い幅。 */
  function widthBetweenRows(handTop: number): number {
    const west = width / 2 - rowLineAt(table, "west", opponents, handTop),
      east = rowLineAt(table, "east", opponents, handTop) - width / 2,
      // 列を置く幅の半分のうち、列の端から線までに要る長さ（牌の幅が 1）。
      reach = (span - PLAYER_ROW_MARGIN) / 2 + SIDE_ROW_CLEARANCE;
    return (Math.min(west, east) * span) / reach;
  }
  /** 手前の列を置く幅を、画面のどれだけに映すか。牌の大きさは対面の牌から決める。 */
  function handWidth(tableHeight: number): number {
    const wanted = Math.min(
      framing.handWidth(width / uiScale) * uiScale,
      span *
        Math.max(
          framing.handMinimum,
          oppositeTileWidth(table, opponents) / OPPOSITE_TO_HAND,
        ),
    );
    if (!framing.sideRows) return wanted;
    const readable = (span * READABLE_FACE) / TILE_GLYPH.width;
    return Math.min(
      wanted,
      Math.max(widthBetweenRows(tableHeight + gap), readable),
    );
  }
  /** 卓を distance 離して見て、卓の絵と手前の手牌を上下に並べる。卓の絵は、置く所まで動かす。 */
  function arrange(distance: number) {
    aimTable(table, MathUtils.degToRad(framing.elevation), distance);
    const image = screenRect(table, ...boxes);
    slideImage(table, (width - image.w) / 2 - image.x, -image.y);
    const row = handRow.fit(handWidth(image.h)),
      // 手前の牌の下に underHand を残す。手牌を囲む箱の手前の余白で足りない分を、画面の下に空ける。
      bottom = Math.max(
        framing.bottom * uiScale,
        framing.underHand * uiScale - (row.y + row.h - handRow.bottom()),
      ),
      total = image.h + gap + row.h + barRoom,
      free = height - top - bottom - total,
      tableTop = top + Math.max(0, free) * framing.spare;
    slideImage(table, 0, tableTop);
    return { image, row, total, free, tableTop };
  }

  const hudTopOf = (tableTop: number) =>
    Math.max(
      framing.hudTop * uiScale,
      framing.hudAboveTable === null
        ? 0
        : tableTop - framing.hudAboveTable * uiScale,
    );
  /** 牌を入れないドラ表示の矩形。 */
  const keepOut = (tableTop: number): KeepOut | null =>
    hud && {
      rect: { x: hud.left, y: hudTopOf(tableTop), w: hud.width, h: hud.height },
      gap: TAG_CLEARANCE * uiScale,
    };
  /** 真ん中に置いた列の端がドラ表示に映るか。卓と一緒に動くドラ表示からは、卓を小さくしても離れないので見ない。 */
  function rowsUnderHud(tableTop: number): boolean {
    const keep = framing.hudAboveTable === null ? keepOut(tableTop) : null;
    return keep !== null && rowsMeet(table, opponents, keep);
  }
  /** 上家か下家の名札が、列の真ん中の外に入らないか。 */
  function sideTagsCut(): boolean {
    const west = rowMiddle(table, "west", opponents),
      east = rowMiddle(table, "east", opponents);
    return (
      west.x + sides.left < sides.tag ||
      width + sides.right - (east.x + east.w) < sides.tag
    );
  }

  // 全てが画面に入るまで、卓を少しずつ遠ざける。
  let placed = arrange(DISTANCE.first);
  for (let i = 1; i < DISTANCE.tries; i++) {
    if (
      placed.image.w <= tableRoom &&
      placed.free >= 0 &&
      !rowsUnderHud(placed.tableTop) &&
      !(framing.sideRows && sideTagsCut())
    )
      break;
    placed = arrange(DISTANCE.first + i * DISTANCE.step);
  }
  const { image, row, total, tableTop } = placed,
    handTop = tableTop + image.h + gap,
    // 列は左右の真ん中に置き、左の端が handInset より外に出る分だけ右へずらす。
    handLeft = Math.max(framing.handInset * uiScale, (width - row.w) / 2);
  slideImage(hand, handLeft - row.x, handTop - row.y);
  const keep = keepOut(tableTop);
  return {
    hand: {
      x: handLeft,
      y: handTop,
      w: row.w,
      h: handRow.bottom() - handTop,
      start: handRow.start(),
    },
    playbackTop:
      barGap +
      (framing.bar.below === "hand" ? handTop + row.h : tableTop + image.h),
    reviewTop: tableTop + total + REVIEW_GAP,
    hudTop: hudTopOf(tableTop),
    hud: keep && keep.rect,
    slots: keep ? clipSlots(table, opponents, keep) : opponents.slots,
    handLine: handRow.lineOn(table),
    expansion: tableExpansion(table, opponents, framing.surface.fill),
  };
}

/** 画面に合わせたカメラを、次に画面が変わるまで使い回す。 */
export interface CompositionFitter {
  /** 2 つのカメラを画面に収める。前と同じ画面なら、カメラに触れず、前と同じオブジェクトを返す。 */
  fit(request: CompositionRequest): Composition;
}

/**
 * 卓のカメラと手前の手牌のカメラを合わせる。
 *
 * @param span 自家の列を置く幅（対局でいちばん長い列を置く幅）
 */
export function createCompositionFitter(
  camera: PerspectiveCamera,
  handCamera: PerspectiveCamera,
  span: number,
): CompositionFitter {
  let last: { readonly key: string; readonly composition: Composition } | null =
    null;
  return {
    fit(request) {
      const key = JSON.stringify(request);
      if (last?.key !== key)
        last = {
          key,
          composition: compose(camera, handCamera, span, request),
        };
      return last.composition;
    },
  };
}
