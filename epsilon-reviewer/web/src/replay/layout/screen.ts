import type { CSSProperties } from "react";
import type { TableStyle } from "../../settings/settings.ts";

/** 卓の牌の並べ方を決める配置。横長の画面と、縦に持った電話。 */
export type Layout = "desktop" | "portrait";

/** 画面の大きさ（CSS の px）。 */
export interface Viewport {
  readonly width: number;
  readonly height: number;
}

/** 画面の中で卓と部品を並べる枠の大きさと、枠の左・右・上に余る画面の幅と高さ（px）。 */
export interface Frame extends Viewport {
  readonly left: number;
  readonly right: number;
  readonly top: number;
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

/**
 * 再生の画面の形。部品の並べ方は、配置と卓の見せ方の組で決まる。
 *
 * - desktop の sidebar: 卓の右の欄に、AI の候補・解析の指標・再生の操作を並べる。
 * - desktop の overlay: 卓を画面いっぱいに映し、AI の候補を卓の左に重ね、操作バーを手前の手牌の下に置く。
 * - portrait の sidebar: 卓の下に、desktop の右の欄と同じ欄を並べる。
 * - portrait の overlay: 卓の右上に再生の操作を重ね、卓の下に AI の候補か直近の行動の一覧を並べる。
 */
export interface Screen {
  readonly layout: Layout;
  readonly style: TableStyle;
  readonly frame: Frame;
  /** 部品と間隔の縮尺。 */
  readonly scale: number;
  /** 横長の配置で、部品の縮尺が下限になる枠より小さい枠か。横に持った電話の画面がこれに当たる。 */
  readonly small: boolean;
  /** 卓の右の欄の幅（px）。右の欄の無い形では 0。 */
  readonly sidebar: number;
  /** ドラ表示の牌の幅（px）。 */
  readonly doraTile: number;
  /** ドラ表示を画面の左の端から離す長さ（px）。 */
  readonly hudInset: number;
  readonly scenario: ScenarioPlace;
  /** もしもの操作の欄と、編集の欄の縮尺。 */
  readonly scenarioScale: number;
  readonly editorScale: number;
  /** 卓の右上に開くもしもの操作の欄の、大きさの下限（px）。ほかの所に出す形では null。 */
  readonly scenarioPanel: Viewport | null;
}

/** 横長の枠の、幅と高さの比。 */
const DESKTOP_ASPECT = 16 / 9;
/** 横長の画面の部品と間隔の大きさの基準にする枠の幅（px）。部品と間隔は、枠の幅とこの幅の比で拡大・縮小する。 */
const REFERENCE_WIDTH = 1440;
/** 部品と間隔の縮尺の下限。横に持った電話の小さい画面でも、文字が読め、ボタンを指で押せる大きさを保つ。 */
const MINIMUM_SCALE = 0.64;
/**
 * 縮尺が下限になる枠の大きさ（px）。画面がこれより低くても、枠の幅はここまで広げる。これより小さい枠では、部品を縮め
 * ずに卓のまわりを詰める。
 */
const SMALLEST_WIDTH = Math.ceil(MINIMUM_SCALE * REFERENCE_WIDTH);
const SMALLEST_HEIGHT = Math.round(SMALLEST_WIDTH / DESKTOP_ASPECT);
/** 縦の配置にする画面の幅の上限（px）。 */
const PORTRAIT_WIDTH = 680;

/** Overlay の候補欄の右端（縮尺が 1 のときの px。review.css の .em-action-candidates の left と width の和）。 */
const CANDIDATE_COLUMN_RIGHT = 204;
/**
 * Overlay で、卓の左右それぞれに空ける幅（縮尺が 1 のときの px）。左は候補欄と、その右の間。右も同じだけ空けて、卓と
 * 操作バーを枠の真ん中に置く。
 */
export const OVERLAY_SIDE = CANDIDATE_COLUMN_RIGHT + 12;

/**
 * もしもの操作と編集の欄の縮尺の下限と、右の欄の 1 行と小さい欄の縮尺。小さい画面でも、ボタンを指で押せる大きさを
 * 保つ。
 */
const SCENARIO_MINIMUM_SCALE = 0.85;
const SMALL_SCENARIO_SCALE = 0.8;
/** 卓の右上に開くもしもの操作の欄の、縮尺が 1 のときの高さと、幅の下限（px）。 */
const SCENARIO_HEIGHT = 83.4;
const SCENARIO_WIDTHS = { table: 200, tableSmall: 164 } as const;

/**
 * ドラ表示の牌の厚み・影・角の丸みと、牌の間・余白を決めた牌の幅（px）。牌がこれより小さい形では、それらを牌の幅に
 * 比例して小さくし、小さい牌でも同じ形に見せる。
 */
const DORA_REFERENCE_TILE = 46;
/** 縮尺が 1 のときの、ドラ表示の牌 5 枚の外の幅（牌の間 4 つと左右の余白）。table.css の .em-dora の値の和。 */
const DORA_SPACING = 22;

/** 画面の大きさと卓の見せ方から、画面の形を決める。 */
export function layoutScreen(viewport: Viewport, style: TableStyle): Screen {
  const { width, height } = viewport;
  if (width <= PORTRAIT_WIDTH && height > width)
    return {
      layout: "portrait",
      style,
      frame: { width, height, left: 0, right: 0, top: 0 },
      scale: 1,
      small: false,
      sidebar: 0,
      doraTile: 23,
      hudInset: 10,
      scenario: "head",
      scenarioScale: 1,
      editorScale: 1,
      scenarioPanel: null,
    };
  const frame = desktopFrame(viewport),
    scale = Math.max(MINIMUM_SCALE, frame.width / REFERENCE_WIDTH),
    small = frame.width < SMALLEST_WIDTH || frame.height < SMALLEST_HEIGHT,
    // 280px を下限にし、幅の狭い枠では枠の幅の 36% までにして、卓に幅を残す。
    sidebar =
      style === "sidebar"
        ? Math.max(Math.min(280, frame.width * 0.36), 340 * scale)
        : 0,
    scenario = desktopScenario(style, scale, small),
    editorScale = Math.max(SCENARIO_MINIMUM_SCALE, scale),
    scenarioScale = scenario === "table" ? editorScale : SMALL_SCENARIO_SCALE;
  return {
    layout: "desktop",
    style,
    frame,
    scale,
    small,
    sidebar,
    // 小さい枠の Sidebar では、卓が欄の左の残りを埋めて左上の空きが狭いので、牌を卓の幅に合わせる。
    doraTile: Math.round(
      style === "sidebar" && small
        ? (frame.width - sidebar) / 28
        : frame.width / 30,
    ),
    hudInset: 12 * scale,
    scenario,
    scenarioScale,
    editorScale,
    scenarioPanel:
      scenario === "bar"
        ? null
        : {
            width: SCENARIO_WIDTHS[scenario],
            height: SCENARIO_HEIGHT * scenarioScale,
          },
  };
}

/**
 * 画面に収まるいちばん大きい 16:9 の枠を、画面の下の端に付けて左右の真ん中に置く。画面の縦横の比が変わっても、枠の
 * 中の卓と手牌の並びは変わらない。枠の外に余る所には卓の絵を続け、ドラ表示・もしもの操作・右の欄は画面の端に寄せる。
 */
function desktopFrame(viewport: Viewport): Frame {
  const width = Math.min(
      viewport.width,
      Math.max(Math.round(viewport.height * DESKTOP_ASPECT), SMALLEST_WIDTH),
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
 * 横長の画面で、もしもの操作を出す所。卓の右上の欄は、中の縮尺が下限より小さくならないので、枠が小さいほど卓に対して
 * 大きくなり、対面の手牌や下家の副露に掛かる。Sidebar では卓の右上の空きが狭いので、縮尺が下限になる枠では右の欄の中の
 * 1 行にする。Overlay では卓の左右に空きがあるので、小さい枠でだけ、小さい欄にする。
 */
function desktopScenario(style: TableStyle, scale: number, small: boolean) {
  if (style === "sidebar")
    return scale < SCENARIO_MINIMUM_SCALE ? "bar" : "table";
  return small ? "tableSmall" : "table";
}

/**
 * 卓と部品を並べる枠の要素に書く、画面の形の class と、枠の位置・大きさ・部品の縮尺の変数。横長の sidebar では、右の欄を
 * 画面の右の端に付け、枠の右に余る幅は卓と欄の間（--em-frame-gap）に空ける。
 */
export function screenProps(screen: Screen) {
  const { layout, style, frame, small, sidebar, doraTile, scenarioPanel } =
      screen,
    gap = sidebar > 0 ? frame.right : 0,
    doraUnit = Math.min(1, doraTile / DORA_REFERENCE_TILE);
  return {
    className: `em-device is-${layout} is-${style}${small ? " is-small" : ""}`,
    style: {
      left: frame.left,
      top: frame.top,
      width: frame.width + gap,
      height: frame.height,
      "--em-frame-left": `${frame.left}px`,
      "--em-frame-right": `${frame.right - gap}px`,
      "--em-frame-top": `${frame.top}px`,
      "--em-frame-gap": `${gap}px`,
      "--u": `${screen.scale}px`,
      "--em-sidebar": `${sidebar}px`,
      "--em-hud-inset": `${screen.hudInset}px`,
      "--em-dora-tile": `${doraTile}px`,
      "--em-dora-unit": `${doraUnit}px`,
      "--em-dora-width": `${doraTile * 5 + DORA_SPACING * doraUnit}px`,
      "--em-scenario-unit": `${screen.scenarioScale}px`,
      "--em-scenario-width": scenarioPanel && `${scenarioPanel.width}px`,
      "--em-editor-unit": `${screen.editorScale}px`,
    } as CSSProperties,
  };
}
