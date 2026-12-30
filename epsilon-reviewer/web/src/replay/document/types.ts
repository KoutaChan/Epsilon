import type {
  CandidateSet,
  EventKind,
  ResultModel,
  RoundOutcome,
  TableState,
} from "@epsilon-reviewer/protocol/result";
import type { MessageKey } from "../../language/catalog.ts";

/** 読み込んだ対局と、その解析。 */
export interface Game {
  /** 席ごとの名前。名前の無い席は空の文字列。 */
  readonly names: readonly string[];
  /** 席ごとの最終の持ち点。 */
  readonly finalScores: readonly number[];
  /** 解析したモデル。学んだ報酬（reward）があれば、損失をその単位で出せる。 */
  readonly model: ResultModel;
  /** 価値を推定するモデルで、表示する確率を作る温度。無ければ、候補の値は確率。 */
  readonly temperature: number | undefined;
  readonly rounds: readonly Round[];
  /** 再生の位置。対局の始めから順に並ぶ。 */
  readonly positions: readonly Position[];
}

export interface Round {
  /** 文書の rounds の何番目か。もしもの要求で局を指す番号。 */
  readonly index: number;
  /** (場風) × 席の数 + (局 − 1)。 */
  readonly roundIndex: number;
  readonly honba: number;
  readonly dealer: number;
  /** 席の数（4 人か 3 人）。 */
  readonly seats: number;
  /** 局の始めから順に並べた局面。局面が変わるイベントごとに 1 つ増える。変わらない席と配列は、前の局面と同じオブジェクト。 */
  readonly tables: readonly TableState[];
  /** この局の再生の位置。Game.positions の first から end の手前まで。 */
  readonly first: number;
  readonly end: number;
}

/** 再生の位置で見せる物。卓、局の精算、対局の結果。 */
export type Stage = "table" | "round-result" | "match-result";

export interface Position {
  readonly stage: Stage;
  /** Game.rounds の何番目の局か。 */
  readonly round: number;
  readonly event: GameEvent;
  /** 見せる局面（Round.tables の番号）。判断のある位置では、その判断の局面。 */
  readonly frame: number;
  /** この位置での判断。席ごとに 1 つまで。 */
  readonly decisions: readonly Decision[];
  /** 局の精算の位置での、和了（ダブロンなら人数分）か流局。 */
  readonly outcomes: readonly RoundOutcome[];
}

export interface GameEvent {
  readonly kind: EventKind;
  /** 動いた席。席の無いイベントでは -1。 */
  readonly seat: number;
  /** イベントの直後の局面（Round.tables の番号）。 */
  readonly frame: number;
  /** 行動の名前。 */
  readonly action: MessageKey;
  /** 行動に添えて伝える牌。 */
  readonly tiles: readonly string[];
}

export interface Decision {
  readonly seat: number;
  /** 判断の結果として起きたイベントが、牌譜の何番目か。もしもの要求で判断を指す番号。 */
  readonly eventIndex: number;
  readonly set: CandidateSet;
}

export type WinOutcome = Extract<RoundOutcome, { type: "hora" }>;
