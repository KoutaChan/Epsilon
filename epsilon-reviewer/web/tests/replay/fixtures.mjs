// テスト用の解析結果の文書を組み立てる。

import { RESULT_FORMAT } from "@epsilon-reviewer/protocol/result";
import { HONOR_CODES, RED_FIVES } from "@epsilon-reviewer/protocol/tiles";
import { readGame } from "../../src/replay/document/readGame.ts";

export function player(fields = {}) {
  return {
    score: 25000,
    riichi: false,
    hand: [],
    draw: null,
    river: [],
    melds: [],
    nuki: 0,
    ...fields,
  };
}

/** @param players 席ごとの、既定と違う所 */
export function table(players = {}, fields = {}, seats = 4) {
  return {
    players: Array.from({ length: seats }, (_, seat) => player(players[seat])),
    dora: ["1m"],
    honba: 0,
    kyotaku: 0,
    remaining: 60,
    activeSeat: 0,
    ...fields,
  };
}

/** @param marks 付いている印（tsumogiri・riichi・called）。印は true のときだけ書く */
export function discard(tile, ...marks) {
  return { tile, ...Object.fromEntries(marks.map((mark) => [mark, true])) };
}

export function meld(
  type,
  tiles,
  { from = 2, calledIndex = 0, addedIndex = -1 } = {},
) {
  return { type, tiles, from, calledIndex, addedIndex };
}

export function event(kind, actor, fields = {}) {
  return {
    event: kind,
    ...(actor === undefined ? {} : { actor }),
    ...fields,
  };
}

/** 席の変わった所だけを書いた差分を持つイベント。 */
export function change(kind, seat, player, fields = {}) {
  return event(kind, seat, {
    delta: { players: [{ seat, ...player }], ...fields },
  });
}

export function decision(seat, candidates, chosen) {
  return { seat, candidates, ...(chosen === undefined ? {} : { chosen }) };
}

/** 和了のイベント。@param points 席ごとの精算の後の持ち点。省くと点は動かない */
export function hora(actor, target, winningTile = "1m", points, details = {}) {
  return event("hora", actor, {
    outcome: {
      type: "hora",
      actor,
      target,
      winningTile,
      details: {
        han: 1,
        fu: 30,
        points: 1000,
        yakuman: 0,
        yaku: [],
        ...details,
      },
    },
    ...(points && {
      delta: { players: points.map((score, seat) => ({ seat, score })) },
    }),
  });
}

/** 局。start_kyoku は付けて返す。 */
export function round(steps, fields = {}) {
  return {
    roundIndex: 0,
    honba: 0,
    dealer: 0,
    firstEvent: 0,
    start: table(),
    steps: [event("start_kyoku"), ...steps],
    ...fields,
  };
}

export function resultDocument(rounds, fields = {}, seats = 4) {
  return {
    format: RESULT_FORMAT,
    resultId: "00000000-0000-4000-8000-000000000001",
    createdAt: "2026-11-04T00:00:00.000Z",
    model: {
      modelId: "prism",
      revision: "test",
      displayName: "Prism",
      version: "1",
    },
    record: {
      source: "mjai",
      names: Array.from({ length: seats }, (_, seat) => `Player ${seat + 1}`),
      finalScores: Array(seats).fill(25000),
      roundCount: rounds.length,
    },
    rounds,
    ...fields,
  };
}

/** 局から対局を読む。 */
export function game(rounds, fields, seats) {
  return readGame(resultDocument(rounds, fields, seats));
}

function tileType(tile) {
  const honor = HONOR_CODES.indexOf(tile);
  return honor >= 0
    ? 27 + honor
    : "mps".indexOf(tile[1]) * 9 + Number(tile[0]) - 1;
}

/** 打牌の行動の番号（Action.java の並び）。 */
export function discardAction(
  tile,
  { tsumogiri = false, riichi = false } = {},
) {
  const red = RED_FIVES.indexOf(tile);
  const offset =
    red >= 0
      ? 68 + red + (tsumogiri ? 3 : 0)
      : tileType(tile) + (tsumogiri ? 34 : 0);
  return (riichi ? 294 : 0) + offset;
}

/** 打牌のほかの行動の番号。鳴きは、鳴き方（variant）ごとに別の番号になる。 */
export const ACTIONS = {
  chi: (variant = 0) => 74 + variant,
  pon: (variant = 0) => 155 + variant,
  daiminkan: (variant = 0) => 192 + variant,
  ankan: (variant = 0) => 226 + variant,
  kakan: (variant = 0) => 260 + variant,
  tsumo: 368,
  ron: 369,
  pass: 370,
  kyushu: 371,
  nuki: 372,
};
