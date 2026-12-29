import { actionOf } from "./actions.ts";
import type {
  ModelInfo,
  RankReward,
  RecordSummary,
  RewardUnit,
} from "./model.ts";

// 解析結果の文書。Java が保存するときに 1 回だけ書き、gzip のまま送り、画面が 1 回だけ読む。
// 書く側は、省けるフィールドを書かない（null も書かない）。省いたときの意味は各フィールドの説明に書く。
// 例外は TableState（全てのフィールドを書く）と PlayerDelta.draw（null は「ツモ牌が無くなった」の意味）。

/** 文書の形式の番号。これ以外の番号の文書は開かない。 */
export const RESULT_FORMAT = 7;

export interface ResultDocument {
  format: typeof RESULT_FORMAT;
  /** 小文字の UUID。共有リンクの id も同じ値。 */
  resultId: string;
  /** 解析した時刻（ISO-8601、UTC、ミリ秒まで）。 */
  createdAt: string;
  model: ResultModel;
  record: RecordSummary;
  /**
   * 価値を推定するモデルで、表示に使う温度。あれば、候補の値は最善手との価値の差（損失）で、表示する確率は
   * candidateProbabilities で作る。無ければ、候補の値は確率そのもの。
   */
  temperature?: number;
  rounds: readonly RoundDocument[];
}

/** 解析結果の文書に残す、解析したモデルの情報。 */
export interface ResultModel extends ModelInfo {
  /**
   * 解析したときにモデルが示していた、学んだ報酬。あれば、損失は lossInRewardUnit でその単位の数に直せる。
   * 無ければ、損失はモデルの効用のまま。
   */
  reward?: RankReward;
}

/**
 * 1 局。手順は牌譜の順に並び、判断は、その結果として起きるイベントの直前に置く。人数（4 人か 3 人）は
 * record.names の数。
 */
export interface RoundDocument {
  /** (場風) × 人数 + (局 − 1)。0 が東 1 局。 */
  roundIndex: number;
  honba: number;
  /** 親の席（0..人数 − 1）。 */
  dealer: number;
  /** 局の最初のイベント（start_kyoku）が、牌譜の何番目のイベントか。後に続くイベントの位置は、ここから 1 つずつ増える。 */
  firstEvent: number;
  /** 局の最初の手順の局面。 */
  start: TableState;
  steps: readonly Step[];
}

/** 局の 1 つの手順。event を持てばイベント、seat を持てば判断。 */
export type Step = EventStep | DecisionStep;

/** 牌譜のイベント。位置は、firstEvent に、この局でこれより前にあるイベントの手順の数を足した値。 */
export interface EventStep {
  event: EventKind;
  /** そのイベントの席。無ければ席の無いイベント（-1 として扱う）。 */
  actor?: number;
  /** 直前の手順の局面からの差分。無ければ局面は変わらない。 */
  delta?: StateDelta;
  /** hora と ryukyoku だけが持つ。 */
  outcome?: RoundOutcome;
}

/** 1 つの席の判断。判断の位置は、次のイベントの位置。候補は表示の順（最善手が先）に並ぶ。 */
export interface DecisionStep extends CandidateSet {
  seat: number;
}

/** 判断の候補。もしもの結果も同じ形。 */
export interface CandidateSet {
  candidates: readonly CandidateRow[];
  /**
   * 牌譜で選んだ候補の位置。無ければ、牌譜に選んだ手の無い判断（見えていない応答や、もしもで選べなくなった
   * 手）。
   */
  chosen?: number;
}

/**
 * 1 つの候補。値（損失か確率）は float32 を最短の十進数で書いたもの。牌を持つのは CALL_TYPES の手だけ。
 * 手の種類、ツモ切りか、打牌の牌は、行動の番号から actionOf で求める。
 */
export type CandidateRow =
  | readonly [actionId: number, value: number]
  | readonly [actionId: number, value: number, tiles: readonly string[]];

/** イベントの種類（mjai の名前）。start_game は手順に入れない。 */
export const EVENT_KINDS = [
  "start_kyoku",
  "tsumo",
  "dahai",
  "chi",
  "pon",
  "daiminkan",
  "ankan",
  "kakan",
  "kita",
  "reach",
  "reach_accepted",
  "dora",
  "hora",
  "ryukyoku",
  "end_kyoku",
  "end_game",
] as const;
export type EventKind = (typeof EVENT_KINDS)[number];

/** 局面。players の添字がそのまま席の番号で、人数だけ並ぶ。 */
export interface TableState {
  players: readonly PlayerState[];
  /** めくれたドラ表示牌（めくれた順）。 */
  dora: readonly string[];
  honba: number;
  /** 卓に出ている供託の本数。 */
  kyotaku: number;
  /** 残りのツモの数。 */
  remaining: number;
  /** 手番の席。 */
  activeSeat: number;
}

export interface PlayerState {
  score: number;
  riichi: boolean;
  /** ツモ牌を除いた手牌。tileOrder の順に並ぶ。 */
  hand: readonly string[];
  /** 見えているツモ牌。他家の牌が見えない局面では、他家の値は null。 */
  draw: string | null;
  river: readonly RiverTile[];
  /** 副露と暗槓（鳴いた順）。 */
  melds: readonly Meld[];
  /** 三人打ちで抜いた北の数。四人打ちでは 0。 */
  nuki: number;
}

/** 河の 1 枚。印のフィールドは true のときだけ書く。 */
export interface RiverTile {
  tile: string;
  tsumogiri?: true;
  /** リーチの宣言牌。 */
  riichi?: true;
  /** 鳴かれた牌（河に残したまま数える）。 */
  called?: true;
}

export interface Meld {
  type: "CHI" | "PON" | "DAIMINKAN" | "ANKAN" | "KAKAN";
  /** チー・ポンは 3 枚、槓は 4 枚。表示する順に並ぶ。 */
  tiles: readonly string[];
  /** 鳴いた牌を出した席の番号。暗槓では -1。 */
  from: number;
  /** 横に倒す牌の位置。暗槓では -1。 */
  calledIndex: number;
  /** 加槓で加えた牌の位置（3）。加槓以外では -1。 */
  addedIndex: number;
}

/**
 * 配列の 1 か所を置き換える [位置, 消す数, ...入れる値]。前の配列のその位置から消す数だけ要素を消し、
 * そこへ値を入れる。
 */
export type Splice<T> = readonly [
  index: number,
  removeCount: number,
  ...values: T[],
];

/** 局面の差分。変わったフィールドだけを書く。 */
export interface StateDelta {
  /** 変わった席だけを、席の順に並べる。 */
  players?: readonly PlayerDelta[];
  dora?: Splice<string>;
  honba?: number;
  kyotaku?: number;
  remaining?: number;
  activeSeat?: number;
}

export interface PlayerDelta {
  seat: number;
  score?: number;
  riichi?: boolean;
  hand?: Splice<string>;
  /** 新しいツモ牌。null はツモ牌が無くなったことを表す。 */
  draw?: string | null;
  river?: Splice<RiverTile>;
  melds?: Splice<Meld>;
  /** 抜いた北の新しい数。 */
  nuki?: number;
}

/** 局の結果。流局の理由と点の移動は持たない。 */
export type RoundOutcome =
  | {
      type: "hora";
      actor: number;
      /** ロンされた席。ツモ和了なら actor と同じ。 */
      target: number;
      winningTile: string;
      details: WinDetails;
    }
  | { type: "ryukyoku" };

/** 和了の点数の内訳。 */
export interface WinDetails {
  /** 役満では 0。 */
  han: number;
  /** 役満では書かない。 */
  fu?: number;
  /** 本場・供託・包を含まない和了点。ツモなら、払う席の支払いの合計。 */
  points: number;
  /** 役満の倍数。役満でなければ 0。 */
  yakuman: number;
  yaku: readonly Yaku[];
  /** 裏ドラ表示牌。リーチの和了でなければ書かない。 */
  uraIndicators?: readonly string[];
}

export interface Yaku {
  code: string;
  han: number;
  yakuman: number;
}

/** 候補の牌を返す。CALL_TYPES の手は行に書いた牌、打牌は行動の番号で決まる牌、ほかの手は空。 */
export function candidateTiles(row: CandidateRow): readonly string[] {
  if (row.length === 3) return row[2];
  const { tile } = actionOf(row[0]);
  return tile === null ? [] : [tile];
}

/**
 * 損失から表示する確率を作る: p_i = exp(-loss_i / temperature) / Σ_j exp(-loss_j / temperature)。
 * 和は候補の順に binary64 で足し、各値を float32 に丸める。
 */
export function displayProbabilities(
  losses: readonly number[],
  temperature: number,
): number[] {
  const weights = losses.map((loss) => Math.exp(-loss / temperature));
  let total = 0;
  for (const weight of weights) total += weight;
  return weights.map((weight) => Math.fround(weight / total));
}

/** 判断の候補を表示する確率を、候補の順に返す。temperature には文書の temperature を渡す。 */
export function candidateProbabilities(
  set: CandidateSet,
  temperature: number | undefined,
): readonly number[] {
  const values = set.candidates.map((row) => row[1]);
  return temperature === undefined
    ? values
    : displayProbabilities(values, temperature);
}

/** 判断の候補の損失を、候補の順に返す。価値を推定しないモデルなら null。 */
export function candidateLosses(
  set: CandidateSet,
  temperature: number | undefined,
): readonly number[] | null {
  return temperature === undefined ? null : set.candidates.map((row) => row[1]);
}

/** 報酬の単位ごとの、単位の名前を引く言語のキー。 */
export const REWARD_UNIT_KEYS = {
  TENHOU_PT: "replay.unitTenhouPt",
  RANK: "replay.unitRank",
} as const satisfies Record<RewardUnit, string>;
export type RewardUnitKey = (typeof REWARD_UNIT_KEYS)[RewardUnit];

/**
 * 価値の差（候補の損失、その平均、悪手の線）を、モデルが学んだ報酬の単位の数に直す: loss × reward.scale。
 * 報酬の無いモデルでは、モデルの効用のまま返す。
 */
export function lossInRewardUnit(
  loss: number,
  reward: RankReward | undefined,
): number {
  return reward === undefined ? loss : loss * reward.scale;
}

/** 報酬の単位の名前を引く言語のキーを返す。報酬の無いモデルでは null で、単位を出さない。 */
export function rewardUnitKey(
  reward: RankReward | undefined,
): RewardUnitKey | null {
  return reward === undefined ? null : REWARD_UNIT_KEYS[reward.unit];
}

/** 解析結果を書き出すときのファイル名。 */
export function resultFileName(resultId: string): string {
  return `${resultId}.epsilon-reviewer.json.gz`;
}
