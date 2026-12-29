import type { WinDetails } from "@epsilon-reviewer/protocol/result";
import type { EventSnapshot, PlayerSnapshot, Snapshot } from "./types.ts";

export interface WinningHand {
  readonly player: PlayerSnapshot;
  readonly method: "tsumo" | "ron";
  readonly target: number;
  readonly hand: readonly string[];
  readonly winningTile: string;
  /** 採点の内訳。牌譜に内訳が無ければ null。 */
  readonly details: WinDetails | null;
}

export function collectWinningHands(
  outcomes: readonly EventSnapshot[],
): readonly WinningHand[] {
  return outcomes.flatMap<WinningHand>((step) => {
    if (step.eventType !== "hora") return [];
    const { outcome } = step;
    const player = step.players[outcome.actor]!;
    return [
      {
        player,
        method: outcome.target === outcome.actor ? "tsumo" : "ron",
        target: outcome.target,
        hand: player.hand,
        winningTile: outcome.winningTile,
        details: outcome.details ?? null,
      },
    ];
  });
}

// 局の始めから精算の後までの点数の増減を、席ごとに返す。立直棒の支払いも含むので、和了の収支だけとは合わない。
export function roundScoreChanges(
  start: Snapshot,
  settled: Snapshot,
): readonly number[] {
  return settled.players.map(
    (player) => player.score - start.players[player.seat]!.score,
  );
}

/** 満貫以上の和了の呼び名。 */
export type LimitName =
  | "mangan"
  | "haneman"
  | "baiman"
  | "sanbaiman"
  | "kazoeYakuman";

/**
 * 翻と符から、満貫以上の和了の呼び名を返す。満貫に届かない和了、役満（倍率で表す）、翻の分からない和了は null。
 * 4 翻以下は、基本点（符 × 2 の (翻 + 2) 乗）が 2000 に届けば満貫。切り上げ満貫は無い。
 */
export function limitName(details: WinDetails | null): LimitName | null {
  if (!details || details.yakuman || details.han === undefined) return null;
  const { han, fu } = details;
  if (han >= 13) return "kazoeYakuman";
  if (han >= 11) return "sanbaiman";
  if (han >= 8) return "baiman";
  if (han >= 6) return "haneman";
  if (han >= 5) return "mangan";
  return fu !== undefined && fu * 2 ** (han + 2) >= 2000 ? "mangan" : null;
}

/** 聴牌料より大きい点の動き。荒牌の流局でこれを超えて点が増えた席があれば、流し満貫。 */
const LARGEST_TENPAI_PAYMENT = 3000;
const RIICHI_DEPOSIT = 1000;

export interface DrawSummary {
  /** 途中流局（abortive）、流し満貫（nagashi）、それ以外の荒牌の流局（exhaustive）。 */
  readonly kind: "exhaustive" | "abortive" | "nagashi";
  /**
   * 荒牌の流局で、席ごとに聴牌していたか。聴牌料の動きから読むので、聴牌料の動かない流局（全員が聴牌か、全員が不聴）と、
   * 途中流局・流し満貫では null。
   */
  readonly tenpai: readonly boolean[] | null;
  /** 流し満貫を成立させた席。流し満貫でなければ空。 */
  readonly nagashi: readonly number[];
}

/**
 * 流局の種類と聴牌を、局面から読む。解析結果は流局の理由と点の移動を持たないので、残りのツモの数（残っていれば途中流局）と、
 * 局の始めからの点の動き（立直棒の分は除く）で見分ける。
 */
export function summarizeDraw(start: Snapshot, settled: Snapshot): DrawSummary {
  if (settled.remaining > 0)
    return { kind: "abortive", tenpai: null, nagashi: [] };
  const moved = settled.players.map(
    (player) =>
      player.score -
      start.players[player.seat]!.score +
      (player.riichi ? RIICHI_DEPOSIT : 0),
  );
  if (moved.some((points) => points > LARGEST_TENPAI_PAYMENT))
    return {
      kind: "nagashi",
      tenpai: null,
      nagashi: settled.players
        .filter((player) => moved[player.seat]! > 0)
        .map((player) => player.seat),
    };
  return {
    kind: "exhaustive",
    tenpai: moved.some((points) => points !== 0)
      ? moved.map((points) => points > 0)
      : null,
    nagashi: [],
  };
}

/** 席ごとの順位（1 から）を返す。同点は起家に近い席（席の番号の小さい方）を上にし、順位は重ねない。 */
export function seatRanks(scores: readonly number[]): readonly number[] {
  const order = scores
    .map((score, seat) => ({ score, seat }))
    .sort((left, right) => right.score - left.score || left.seat - right.seat);
  const ranks = new Array<number>(scores.length);
  order.forEach(({ seat }, index) => (ranks[seat] = index + 1));
  return ranks;
}

/** 最終の点数の高い順に並べ、1 から順位を付ける。同点は起家に近い席（席の番号の小さい方）を上にし、順位は重ねない。 */
export function rankFinalPlayers(
  players: readonly PlayerSnapshot[],
  finalScores: readonly number[],
) {
  return players
    .map((player) => ({
      player,
      score: finalScores[player.seat]!,
    }))
    .sort(
      (left, right) =>
        right.score - left.score || left.player.seat - right.player.seat,
    )
    .map((entry, index) => ({ ...entry, rank: index + 1 }));
}
