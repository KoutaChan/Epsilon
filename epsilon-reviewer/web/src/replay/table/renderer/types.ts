import type { EventKind, TableState } from "@epsilon-reviewer/protocol/result";
import type { SeatSlot } from "../../document/seats.ts";
import type { ScenarioPlace, ScreenForm } from "../../layout/screenForm.ts";
import type { Bleed } from "./camera/view.ts";

/** 卓に描く文言。 */
export interface TableLabels {
  readonly remaining: string;
  readonly loadingTiles: string;
  /** 局の短い名前。 */
  readonly round: string;
  /** 東南西北の短い名前。 */
  readonly winds: readonly string[];
}

/** 卓に描く局面と、その見せ方。 */
export interface TableFrame {
  /** 局面。もしもで変えた写しのこともある。players の添字は絶対の席。 */
  readonly snapshot: TableState;
  /** 今の位置のイベント。ツモ牌が届く動きと、最後の打牌の印にだけ使う。 */
  readonly event: { readonly eventType: EventKind; readonly actor: number };
  readonly dealer: number;
  readonly viewSeat: number;
  readonly reveal: boolean;
  readonly animateDraw: boolean;
  readonly form: ScreenForm;
  /** 部品と間隔の縮尺。 */
  readonly uiScale: number;
  /** もしもの操作を出す所と形。卓の右上に開く形では、閉じている間も、名札をその場所に置かない。 */
  readonly scenarioPlace: ScenarioPlace;
  readonly bleed: Bleed;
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
  /** 河の牌。奥から手前の順で、手前の牌が上に重なる。index は河の中の位置（鳴かれた牌も数える）。 */
  readonly rivers: readonly (TargetShape & {
    readonly seat: number;
    readonly index: number;
  })[];
  /** 見ている席の手牌。index は並びの中の位置で、ツモ牌は手牌の枚数になる。 */
  readonly hands: readonly (TargetShape & { readonly index: number })[];
  /** 卓の中央の表示にある点数の欄。 */
  readonly scores: readonly (TargetShape & { readonly seat: number })[];
}

/** 描画が読み書きする、React が作った要素。描画は class 名で要素を探さない。 */
export interface TableHost {
  /** #epsilon-review-material。描画の canvas をここに置き、描いた後に data-ready を付ける。 */
  readonly root: HTMLElement;
  /** .em-board。卓の枠。 */
  readonly board: HTMLElement;
  /** .em-device。カメラを合わせた後の各部の位置を、ここの CSS 変数に書く。 */
  readonly device: HTMLElement;
  readonly playerLabels: Readonly<Record<SeatSlot, HTMLElement>>;
  /** .em-dora-hud。牌も名札もこれを避ける。 */
  readonly dora: HTMLElement;
  /** 名札が避ける、再生の操作の要素。 */
  readonly controls: ReadonlySet<Element>;
  /** 操作バー。卓の見せ方を切り替えると作り直されるので、使うたびに読む。 */
  playback(): HTMLElement | null;
  /** もしもの操作の欄。開いていなければ null。 */
  panel(): HTMLElement | null;
  /** 卓に重ねる候補の欄。無ければ null。 */
  candidates(): HTMLElement | null;
}

export interface TableEvents {
  /** 牌の画像の読み込み、描画、WebGL のコンテキストの失敗を受け取る。 */
  onError(error: Error): void;
  /** もしもの当たり判定を、形が変わったときだけ受け取る。求めていない間は null。 */
  onTargets(targets: TableTargets | null): void;
}

export interface TableRenderer {
  update(frame: TableFrame): void;
  dispose(): void;
}
