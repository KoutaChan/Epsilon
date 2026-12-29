import { actionOf } from "@epsilon-reviewer/protocol/actions";
import {
  candidateLosses,
  candidateProbabilities,
  candidateTiles,
  type CandidateSet,
} from "@epsilon-reviewer/protocol/result";
import type { Candidate } from "./types.ts";

const cache = new WeakMap<CandidateSet, readonly Candidate[]>();

/**
 * 判断の候補の行を、表示用の候補に直す。同じ判断（同じ CandidateSet のオブジェクト）の候補は、初めて見たときに 1 回だけ作って覚える。
 * 温度には解析結果の文書の温度を渡す。覚えた候補は温度で区別しないので、渡す判断はその文書の判断ともしもの答えに限る。
 */
export function readCandidates(
  set: CandidateSet,
  temperature: number | undefined,
): readonly Candidate[] {
  const cached = cache.get(set);
  if (cached) return cached;
  const probabilities = candidateProbabilities(set, temperature);
  const losses = candidateLosses(set, temperature);
  const candidates = set.candidates.map((row, index): Candidate => {
    const { type, tsumogiri } = actionOf(row[0]);
    return {
      actionId: row[0],
      type,
      tiles: candidateTiles(row),
      probability: probabilities[index]!,
      valueLoss: losses?.[index] ?? null,
      chosen: index === set.chosen,
      tsumogiri,
    };
  });
  cache.set(set, candidates);
  return candidates;
}

/** 候補欄に出す上位の件数。 */
const LISTED = 3;

/**
 * 候補欄に出す行を返す。上位 3 件と、上位に入らなかった実際の選択（本来の順位のまま、区切って末尾に出す）と、
 * 欄が収まらないときに外す 3 番目の候補（実際の選択が上位の外にあれば、その場所を実際の選択に譲る）。3 番目の候補が
 * 実際の選択なら外さない。
 * もしもの比較の間は、実際の選択を出さない。実際の選択は元の局面での手で、もしもの局面の手ではないため。出さない分、比較の行で高くなった欄も画面に収まる。
 *
 * @param all 上位 3 件に絞らず、全部の候補を順位のまま返す。送れる欄に出すとき
 */
export function listedCandidates(
  candidates: readonly Candidate[],
  comparing: boolean,
  all = false,
): {
  top: readonly Candidate[];
  outside: Candidate | null;
  yielding: Candidate | null;
} {
  if (all) return { top: candidates, outside: null, yielding: null };
  const top = candidates.slice(0, LISTED);
  const outside = comparing
    ? null
    : (candidates.slice(LISTED).find((candidate) => candidate.chosen) ?? null);
  const third = top[LISTED - 1];
  return {
    top,
    outside,
    yielding: third && !third.chosen ? third : null,
  };
}
