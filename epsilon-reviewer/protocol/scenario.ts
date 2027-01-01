import type { CandidateSet, TableState } from "./result.ts";

/** もしもで評価し直す 1 つの判断。 */
export interface ScenarioQuery {
  /** 文書の rounds の何番目か。 */
  round: number;
  /** 判断の結果として起きた手順の位置（文書の全体を通した番号）。 */
  eventIndex: number;
  /** 判断する席。 */
  seat: number;
  edits: ScenarioEdits;
  /**
   * 他家の打牌にチーかポンをしたことにするなら、その候補の行動の番号。書くと、鳴いた後の打牌を評価する。
   */
  call?: number;
}

/**
 * 判断の局面に加える変更。牌は判断の時点の表示での位置で指し、数は判断の時点の値で書く。省いた項目は変えない。
 */
export interface ScenarioEdits {
  rivers?: readonly RiverEdit[];
  dora?: readonly DoraEdit[];
  hand?: readonly HandEdit[];
  /** 席ごとの持ち点。 */
  scores?: readonly number[];
  honba?: number;
  kyotaku?: number;
  /** 席ごとの抜いた北の数。 */
  nuki?: readonly number[];
}

/** 河の牌を 1 枚変える。鳴かれた牌は変えられない。 */
export interface RiverEdit {
  seat: number;
  /** 河の何番目か（鳴かれた牌も数える）。 */
  index: number;
  tile: string;
  /** 変えた後の印。判断する席の打牌では、牌譜と同じ値を送る。 */
  tsumogiri: boolean;
}

/** めくれているドラ表示牌を 1 枚変える。 */
export interface DoraEdit {
  /** めくった順の何番目か。0 は局の始めの表示牌。 */
  index: number;
  tile: string;
}

/** 判断する席の手牌を 1 枚変える。リーチの後は変えられない。 */
export interface HandEdit {
  /** 手牌の何番目か。手牌の枚数と同じ値ならツモ牌。 */
  index: number;
  tile: string;
}

export interface ScenarioAnswer extends CandidateSet {
  /**
   * 評価したモデルの表示の温度（意味は ResultDocument と同じ）。解析したバージョンのモデルがもう使えなければ、同じ報酬で
   * 学んだ、同じモデルの別のバージョンで評価するので、文書の温度と違うことがある。
   */
  temperature?: number;
  /** 変更のために、元の局面から変わった状況（判断への影響の重い順）。 */
  warnings: readonly ScenarioWarning[];
  /** 鳴いた後の局面。call を書いたときだけある。 */
  table?: TableState;
}

/** 変わった状況の種類。 */
export const SCENARIO_WARNING_KINDS = [
  "furiten",
  "double_riichi",
  "ippatsu",
  "first_turn",
  "rinshan",
  "last_tile",
  "kan_dora_delay",
] as const;
export type ScenarioWarningKind = (typeof SCENARIO_WARNING_KINDS)[number];

/** 振聴の原因。待ち牌が自分の河にある・同じ巡の見逃し・リーチの後の見逃し。 */
export const FURITEN_KINDS = ["discard", "temporary", "riichi"] as const;
export type FuritenKind = (typeof FURITEN_KINDS)[number];

export interface ScenarioWarning {
  kind: ScenarioWarningKind;
  /** 変わった席。ダブルリーチと一発だけが持つ。 */
  seat?: number;
  /** その状況になったなら true、その状況でなくなったなら false。 */
  gained: boolean;
  /** 今の振聴の原因。振聴になったときだけ持つ。 */
  furiten?: FuritenKind;
}
