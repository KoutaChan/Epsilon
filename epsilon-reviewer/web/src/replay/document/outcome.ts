import type {
  RoundOutcome,
  TableState,
  WinDetails,
} from "@epsilon-reviewer/protocol/result";
import type { WinOutcome } from "./types.ts";

/** 荒牌の流局、途中流局、流し満貫。 */
export type DrawKind = "exhaustive" | "abortive" | "nagashi";

/** 精算の表で席に付ける印。和了した席、ロンされた席、流局のときの聴牌と不聴。 */
export type SeatMark =
  | "tsumo"
  | "ron"
  | "nagashi"
  | "dealIn"
  | "tenpai"
  | "noten";

export interface RoundSummary {
  readonly wins: readonly WinOutcome[];
  /** 流局の種類。和了なら null。 */
  readonly draw: DrawKind | null;
  /** 席ごとの、局の始めからの点の増減（立直棒の支払いを含む）、精算の後の順位、印。 */
  readonly seats: readonly {
    readonly change: number;
    readonly rank: number;
    readonly mark: SeatMark | null;
  }[];
}

/** 局の始めと精算の後の局面から、局の結果をまとめる。 */
export function summarizeRound(
  start: TableState,
  settled: TableState,
  outcomes: readonly RoundOutcome[],
): RoundSummary {
  const wins = outcomes.filter((outcome) => outcome.type === "hora");
  const changes = settled.players.map(
    ({ score }, seat) => score - start.players[seat]!.score,
  );
  const order = ranking(settled.players.map(({ score }) => score));
  const { draw, marks } =
    wins.length > 0
      ? { draw: null, marks: changes.map((_, seat) => winMark(wins, seat)) }
      : readDraw(settled, changes);
  return {
    wins,
    draw,
    seats: changes.map((change, seat) => ({
      change,
      rank: order.indexOf(seat) + 1,
      mark: marks[seat] ?? null,
    })),
  };
}

/** ツモ和了かロンか。 */
export function winMethod({ actor, target }: WinOutcome): "tsumo" | "ron" {
  return actor === target ? "tsumo" : "ron";
}

function winMark(wins: readonly WinOutcome[], seat: number): SeatMark | null {
  const win = wins.find(({ actor }) => actor === seat);
  if (win) return winMethod(win);
  return wins.some(({ target }) => target === seat) ? "dealIn" : null;
}

const RIICHI_DEPOSIT = 1000;
/** 聴牌料で 1 つの席に入る点の上限。荒牌の流局でこれより多く増えた席があれば、流し満貫。 */
const LARGEST_TENPAI_PAYMENT = 3000;

/**
 * 解析結果は流局の理由と点の移動を持たないので、残りのツモの数（残っていれば途中流局）と、立直棒を除いた点の増減で
 * 見分ける。全員が聴牌か全員が不聴の流局では点が動かず、どちらかは分からないので、印を付けない。
 */
function readDraw(
  settled: TableState,
  changes: readonly number[],
): { draw: DrawKind; marks: readonly (SeatMark | null)[] } {
  if (settled.remaining > 0) return { draw: "abortive", marks: [] };
  const received = settled.players.map(
    ({ riichi }, seat) => changes[seat]! + (riichi ? RIICHI_DEPOSIT : 0),
  );
  if (received.some((points) => points > LARGEST_TENPAI_PAYMENT))
    return {
      draw: "nagashi",
      marks: received.map((points) => (points > 0 ? "nagashi" : null)),
    };
  return {
    draw: "exhaustive",
    marks: received.some((points) => points !== 0)
      ? received.map((points) => (points > 0 ? "tenpai" : "noten"))
      : [],
  };
}

/** 点の高い順に並べた席の番号。同点では、起家に近い席（番号の小さい方）が上。 */
export function ranking(scores: readonly number[]): readonly number[] {
  return scores
    .map((_, seat) => seat)
    .sort((left, right) => scores[right]! - scores[left]! || left - right);
}

/** 満貫以上の和了の呼び名。 */
export type LimitName =
  | "mangan"
  | "haneman"
  | "baiman"
  | "sanbaiman"
  | "kazoeYakuman";

/** 満貫に届かない和了と、倍率で呼ぶ役満では null。4 翻以下は基本点が 2000 に届けば満貫で、切り上げ満貫は無い。 */
export function limitName({ han, fu, yakuman }: WinDetails): LimitName | null {
  if (yakuman > 0) return null;
  if (han >= 13) return "kazoeYakuman";
  if (han >= 11) return "sanbaiman";
  if (han >= 8) return "baiman";
  if (han >= 6) return "haneman";
  if (han >= 5) return "mangan";
  return fu !== undefined && fu * 2 ** (han + 2) >= 2000 ? "mangan" : null;
}
