import { ChevronsLeft, ChevronsRight } from "lucide-react";
import type { MessageKey } from "../../../language/catalog";
import { useLanguage } from "../../../language/LanguageProvider";
import type { DecisionMark } from "../model/decisionMarks.ts";
import type { TableElements } from "../table/tableElements.ts";
import type { DecisionJumps } from "./useDecisionJumps.ts";

/** 悪手・不一致への移動のボタン。並びは画面の左上から。 */
const JUMPS: readonly {
  readonly key: keyof DecisionJumps;
  readonly label: MessageKey;
  readonly forward: boolean;
}[] = [
  { key: "previousBadMove", label: "replay.previousBadMove", forward: false },
  { key: "nextBadMove", label: "replay.nextBadMove", forward: true },
  { key: "previousMismatch", label: "replay.previousMismatch", forward: false },
  { key: "nextMismatch", label: "replay.nextMismatch", forward: true },
];

/**
 * 見ている席の前後の悪手と、AI の最善と違う判断へ移るボタン。移る先が無い向きのボタンは押せない。
 *
 * @param onJump 押したボタンの移る先で呼ぶ
 */
export function JumpButtons({
  elements,
  jumps,
  onJump,
}: {
  elements: TableElements;
  jumps: DecisionJumps;
  onJump: (mark: DecisionMark) => void;
}) {
  const { t } = useLanguage();
  return (
    <div className="em-review-jumps">
      {JUMPS.map(({ key, label, forward }) => {
        const mark = jumps[key];
        return (
          <button
            key={key}
            ref={elements.control}
            className="em-jump"
            disabled={mark === null}
            onClick={() => mark && onJump(mark)}
          >
            {forward ? null : <ChevronsLeft aria-hidden="true" />}
            <span>{t(label)}</span>
            {forward ? <ChevronsRight aria-hidden="true" /> : null}
          </button>
        );
      })}
    </div>
  );
}
