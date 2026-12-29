import type { TableStyle } from "../../../device/tableStyle.ts";

/** 卓の牌の並べ方を決める配置。横長の画面と、縦に持った電話。.em-device の data-layout に書く。 */
export type Layout = "desktop" | "portrait";

/**
 * 画面の形。横長の画面も縦に持った電話も、卓の見せ方で 2 つに分かれる。PC も、横に持った電話も同じ形で映す。
 *
 * - sidebar: 横長。卓の右の欄に、AI の候補・解析の指標・再生の操作を並べる。
 * - modern: 横長。卓を画面いっぱいに映し、AI の候補を卓の左に重ね、操作バーを手前の手牌の下に置く。
 * - portraitSidebar: 縦に持った電話の Sidebar。卓の下に、sidebar の右の欄と同じ欄を並べる。
 * - portrait: 縦に持った電話の Modern。卓の右上に再生の操作を重ね、卓の下に AI の候補か直近の行動の一覧を並べる。
 */
export type ScreenForm = TableStyle | "portraitSidebar" | "portrait";

/** 画面の大きさ（CSS の px）。 */
export interface Viewport {
  readonly width: number;
  readonly height: number;
}

/** 形ごとの配置。 */
export const LAYOUT_OF: Readonly<Record<ScreenForm, Layout>> = {
  sidebar: "desktop",
  modern: "desktop",
  portraitSidebar: "portrait",
  portrait: "portrait",
};

/**
 * AI の候補と解析の内容を出す所。table は卓の左に重ねる候補欄、side は卓の右の欄、below は卓の下の欄（side と同じ欄）、
 * list は卓の下の一覧。
 */
export type ReviewPlace = "table" | "side" | "below" | "list";

/**
 * 形ごとの、解析の内容を出す所。再生の操作は、side・below では同じ欄に、ほかでは卓に重ねる操作バーに置く。縦の画面
 * （below・list）では、もしもの編集の欄を候補の代わりに出す。横長の画面では、編集の欄を卓の上に浮かべる。もしもの
 * 操作を出す所は scenarioPlace が決める。
 */
export const REVIEW_PLACE: Readonly<Record<ScreenForm, ReviewPlace>> = {
  sidebar: "side",
  modern: "table",
  portraitSidebar: "below",
  portrait: "list",
};

/** 縦の画面の、もしもの操作と編集の欄を卓の下に出す所か。 */
export function isBelow(place: ReviewPlace): place is "below" | "list" {
  return place === "below" || place === "list";
}

/** 解析の欄（AI の候補・解析の指標・再生の操作）を卓の外に置く所か。 */
export function isPanel(place: ReviewPlace): place is "side" | "below" {
  return place === "side" || place === "below";
}

/**
 * もしもの操作（今の状態と、解析する・元の局面を表示・すべて元に戻すのボタン）を出す所と形。
 *
 * - table: 卓の右上。ドラ表示と左右対称の所に、ドラ表示と同じ幅の欄を開く。
 * - tableSmall: 卓の右上。同じ所に、同じ作りを詰めた小さい欄を開く。
 * - bar: 卓の右の欄の、候補と指標の間の 1 行。
 * - head: 卓の下の欄か一覧の先頭。
 */
export type ScenarioPlace = "table" | "tableSmall" | "bar" | "head";

/** もしもの操作を卓の右上に開く形か。 */
export function isOnTable(
  place: ScenarioPlace,
): place is "table" | "tableSmall" {
  return place === "table" || place === "tableSmall";
}

/** 横長の画面で卓と部品を並べる枠の、幅と高さの比。 */
export const DESKTOP_ASPECT = 16 / 9;

/**
 * 画面の中で卓と部品を並べる枠の大きさと、枠の左・右・上に余る画面の幅と高さ（px）。横長の形では、画面に収まる
 * いちばん大きい 16:9 の枠を、画面の下の端に付けて左右の真ん中に置く。画面の縦横の比が変わっても、枠の中の並びは
 * 変わらない。縦の形では、枠は画面そのもの。
 */
export interface Frame extends Viewport {
  readonly left: number;
  readonly right: number;
  readonly top: number;
}

/** 横長の画面の部品と間隔の大きさの基準にする枠の幅（px）。部品と間隔は、枠の幅とこの幅の比で拡大・縮小する。 */
export const DESKTOP_REFERENCE_WIDTH = 1440;
/** 部品と間隔の縮尺の下限。横に持った電話の小さい画面でも、文字が読め、ボタンを指で押せる大きさを保つ。 */
export const MINIMUM_UI_SCALE = 0.64;
/**
 * 部品の縮尺が下限になる 16:9 の枠の大きさ（px）。画面がこれより低くても、枠の幅はここまで広げる。これより小さい枠
 * では、部品を縮めずに卓のまわりを詰める。
 */
export const SMALLEST_SCALED_FRAME: Viewport = {
  width: Math.ceil(MINIMUM_UI_SCALE * DESKTOP_REFERENCE_WIDTH),
  height: Math.round(
    Math.ceil(MINIMUM_UI_SCALE * DESKTOP_REFERENCE_WIDTH) / DESKTOP_ASPECT,
  ),
};
/** Modern の候補欄の右端（縮尺が 1 のときの px。desktop.css の left と width の和）。 */
export const CANDIDATE_COLUMN_RIGHT = 204;
/**
 * Modern で、卓の左右それぞれに空ける幅（縮尺が 1 のときの px）。左は候補欄と、その右の間。右も同じだけ空けて、
 * 卓と操作バーを枠の真ん中に置く。
 */
export const MODERN_SIDE = CANDIDATE_COLUMN_RIGHT + 12;
/**
 * 卓の右上に開くもしもの欄の大きさ（scenario.css の値）。幅はドラ表示と同じで、minWidth（px）を下限にする。
 * height は縮尺が 1 のときの高さ（px）で、欄の中の縮尺は minimumScale より小さくしない。
 */
export const SCENARIO_PANEL = {
  minWidth: 200,
  height: 83.4,
  minimumScale: 0.85,
} as const;
/** 卓の右上に開く小さいもしもの欄の、幅の下限（px）と、欄の中の縮尺（scenario.css の値）。 */
export const SMALL_SCENARIO_PANEL = { minWidth: 164, scale: 0.8 } as const;
/** Modern の操作バーの形ごとの幅（縮尺が 1 のときの px）。desktop.css の部品の幅の和。 */
export const BAR_WIDTHS = { full: 614, compact: 482 } as const;

/** Modern の操作バーの形。full は全部のボタンに文字を付ける。compact は「戻る」「進む」を矢印だけにして幅を詰める。 */
export type BarForm = keyof typeof BAR_WIDTHS;

/**
 * 画面の大きさと卓の見せ方から、画面の形を決める。幅 680px 以下で縦長なら縦の形、それ以外は大きさによらず横長の
 * 形。どちらも卓の見せ方に従う。
 */
export function screenForm(
  { width, height }: Viewport,
  style: TableStyle,
): ScreenForm {
  if (width <= 680 && height > width)
    return style === "sidebar" ? "portraitSidebar" : "portrait";
  return style;
}

/** 画面の大きさと形から、卓と部品を並べる枠を決める。 */
export function screenFrame(viewport: Viewport, form: ScreenForm): Frame {
  if (LAYOUT_OF[form] !== "desktop")
    return { ...viewport, left: 0, right: 0, top: 0 };
  const width = Math.min(
      viewport.width,
      Math.max(
        Math.round(viewport.height * DESKTOP_ASPECT),
        SMALLEST_SCALED_FRAME.width,
      ),
    ),
    height = Math.min(viewport.height, Math.round(width / DESKTOP_ASPECT)),
    left = Math.floor((viewport.width - width) / 2);
  return {
    width,
    height,
    left,
    right: viewport.width - width - left,
    top: viewport.height - height,
  };
}

/**
 * 枠の中の部品と間隔の縮尺。横長の形では枠の幅 / 1440 で、枠の大きさが変わっても、中の並びは同じ比のまま拡大・縮小
 * する。小さい枠では下限で止める。縦の形では 1。
 */
export function uiScale(frame: Viewport, form: ScreenForm): number {
  return LAYOUT_OF[form] === "desktop"
    ? Math.max(MINIMUM_UI_SCALE, frame.width / DESKTOP_REFERENCE_WIDTH)
    : 1;
}

/** 横長の形で、部品の縮尺が下限になる 16:9 の枠より小さい枠か。横に持った電話の画面がこれに当たる。 */
export function isSmall(frame: Viewport, form: ScreenForm): boolean {
  return (
    LAYOUT_OF[form] === "desktop" &&
    (frame.width < SMALLEST_SCALED_FRAME.width ||
      frame.height < SMALLEST_SCALED_FRAME.height)
  );
}

/**
 * もしもの操作を出す所と形。縦の形では卓の下の欄か一覧の先頭、横長の形では卓の右上。卓の右上の欄は、中の縮尺が下限
 * より小さくならないので、枠が小さいほど卓に対して大きくなり、対面の手牌や下家の副露に掛かる。Sidebar では、卓が欄の
 * 左の残りを埋めて右上の空きが狭いので、欄の中の縮尺が下限になる枠では、卓の右の欄の中の 1 行にする。Modern では、
 * 卓の左右に空きがあるので、小さい枠でだけ、小さい欄にする。
 */
export function scenarioPlace(
  frame: Viewport,
  form: ScreenForm,
): ScenarioPlace {
  if (isBelow(REVIEW_PLACE[form])) return "head";
  if (form === "sidebar")
    return uiScale(frame, form) < SCENARIO_PANEL.minimumScale ? "bar" : "table";
  return isSmall(frame, form) ? "tableSmall" : "table";
}

/**
 * Sidebar の欄の幅（px）。縮尺が 1 のとき 340px。280px を下限にし、幅の狭い枠では枠の幅の 36% までにして、卓に幅を
 * 残す。
 */
export function sidebarWidth(frame: Viewport): number {
  return Math.max(
    Math.min(280, frame.width * 0.36),
    340 * uiScale(frame, "sidebar"),
  );
}

/** Modern の操作バーの形。卓の左右に空ける幅の間に収まれば full、収まらなければ compact にする。 */
export function barForm(frame: Viewport): BarForm {
  const scale = uiScale(frame, "modern"),
    room = frame.width - 2 * MODERN_SIDE * scale;
  return BAR_WIDTHS.full * scale <= room ? "full" : "compact";
}
