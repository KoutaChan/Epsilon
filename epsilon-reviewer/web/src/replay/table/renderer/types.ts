import type { TableState } from "@epsilon-reviewer/protocol/result";
import type { SeatSlot } from "../../document/seats.ts";
import type { GameEvent } from "../../document/types.ts";
import type { Screen } from "../../layout/screen.ts";

/** 卓に描く文言。 */
export interface TableLabels {
  readonly remaining: string;
  readonly loadingTiles: string;
  /** 局の短い名前。 */
  readonly round: string;
  /** 席ごとの自風の 1 文字。 */
  readonly winds: readonly string[];
}

/** 卓に描く局面と、その見せ方。 */
export interface TableFrame {
  /** 局面。もしもで変えた写しのこともある。players の添字は絶対の席。 */
  readonly state: TableState;
  /** 今の位置のイベント。ツモ牌が届く動きと、最後の打牌の印にだけ使う。 */
  readonly event: Pick<GameEvent, "kind" | "seat">;
  readonly viewSeat: number;
  readonly reveal: boolean;
  readonly animateDraw: boolean;
  /** 画面の形。卓の右上にもしもの欄を開く形では、閉じている間も、名札をその場所に置かない。 */
  readonly screen: Screen;
  readonly labels: TableLabels;
  /** もしもの当たり判定を送るか。 */
  readonly targets: boolean;
}

/** 卓の枠の左上を原点にした画面の点（0.1 px 単位に丸める）。 */
export type ScreenPoint = readonly [x: number, y: number];

interface TargetShape {
  readonly points: readonly ScreenPoint[];
}

/** もしもで押せる所の、画面上の多角形。席は絶対の席。 */
export interface TableTargets {
  /** 多角形を求めた画面の形。 */
  readonly screen: Screen;
  /** 河の牌。奥から手前の順で、手前の牌が上に重なる。index は河の中の位置（鳴かれた牌も数える）。 */
  readonly rivers: readonly (TargetShape & {
    readonly seat: number;
    readonly index: number;
  })[];
  /** 見ている席の手牌。index は並びの中の位置で、ツモ牌は手牌の枚数になる。 */
  readonly hands: readonly (TargetShape & { readonly index: number })[];
  /** 卓の中央の表示にある点数の欄。 */
  readonly scores: readonly (TargetShape & { readonly seat: number })[];
  /** 三人打ちの、席ごとの抜いた北の全体。まだ抜いていない席では、1 枚目を置く所。 */
  readonly nuki: readonly (TargetShape & { readonly seat: number })[];
}

/** React の ref が指す要素。付いていなければ null。 */
export interface Mounted {
  readonly current: HTMLElement | null;
}

/** 描画が読み書きする、React が作った要素。描画は class 名で要素を探さない。 */
export interface TableHost {
  /** #epsilon-review-material。描画の canvas をここに置き、描いた後に data-ready を付ける。 */
  readonly root: Mounted;
  /** .em-device。カメラを合わせた後の各部の位置を、ここの CSS 変数に書く。 */
  readonly device: Mounted;
  /** .em-board。卓の枠。 */
  readonly board: Mounted;
  readonly labels: Readonly<Record<SeatSlot, Mounted>>;
  /** .em-dora-hud。牌も名札もこれを避ける。 */
  readonly dora: Mounted;
  /** 操作バー。卓の見せ方を切り替えると作り直される。 */
  readonly playback: Mounted;
  /** もしもの操作の欄。開いていなければ付いていない。 */
  readonly panel: Mounted;
  /** 卓に重ねる候補の欄。 */
  readonly candidates: Mounted;
  /** 名札が避ける、再生の操作の要素。 */
  readonly controls: ReadonlySet<Element>;
}

export interface TableEvents {
  /** 牌の画像の読み込み、描画、WebGL のコンテキストの失敗を受け取る。 */
  onError(error: Error): void;
  /** 失われた WebGL のコンテキストが戻って、また描けるようになったときに呼ばれる。 */
  onRestored(): void;
  /** もしもの当たり判定を、形が変わったときだけ受け取る。求めていない間は null。 */
  onTargets(targets: TableTargets | null): void;
}

export interface TableRenderer {
  update(frame: TableFrame): void;
  dispose(): void;
}
