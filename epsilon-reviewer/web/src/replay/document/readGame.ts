import type { RoundDocument } from "@epsilon-reviewer/protocol/result";
import { resultHeader, roundShape } from "./resultShape.ts";
import { fields, inside, list, where } from "./shape.ts";
import { readTimeline } from "./timeline.ts";
import type { Game, Position, Round } from "./types.ts";

/**
 * 解析結果の文書を確かめて、再生に使う形に直す。
 *
 * @throws ReviewFormatError 解析結果の文書として読めない
 */
export function readGame(document: unknown): Game {
  const { model, record, temperature } = resultHeader(document);
  const seats = record.names.length;
  const { rounds: source } = fields<{ rounds: readonly RoundDocument[] }>({
    rounds: where(
      list(roundShape(seats, temperature !== undefined)),
      (rounds) => rounds.length > 0,
      "must not be empty",
    ),
  })(document);
  const positions: Position[] = [];
  const rounds = source.map((round, index): Round => {
    const timeline = inside(`.rounds[${index}]`, () =>
      readTimeline(round, index, index === source.length - 1),
    );
    const first = positions.length;
    positions.push(...timeline.positions);
    return {
      index,
      roundIndex: round.roundIndex,
      honba: round.honba,
      dealer: round.dealer,
      seats,
      tables: timeline.tables,
      first,
      end: positions.length,
    };
  });
  return { ...record, model, temperature, rounds, positions };
}
