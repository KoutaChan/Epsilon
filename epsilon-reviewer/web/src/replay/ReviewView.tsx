import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { ArrowLeft, CircleAlert, LoaderCircle } from "lucide-react";
import { lazy, Suspense, useMemo, type ComponentProps } from "react";
import { useLanguage } from "../language/useLanguage";
import { readGame } from "./document/readGame.ts";
import { ReviewFormatError } from "./document/shape.ts";
import type { Game } from "./document/types.ts";

const Replay = lazy(() =>
  import("./Replay").then((module) => ({ default: module.Replay })),
);

/**
 * 解析結果の画面。文書を読めなければ、読めない所を示す。
 *
 * @param document 受け取ったままの文書。形は、ここで初めて確かめる
 */
export function ReviewView({
  document,
  ...props
}: { document: ResultDocument } & Omit<ComponentProps<typeof Replay>, "game">) {
  const { t } = useLanguage();
  const game = useMemo(() => read(document), [document]);
  const { back } = props;
  if (game instanceof ReviewFormatError)
    return (
      <div className="replay-loading" role="alert">
        <CircleAlert aria-hidden="true" />
        <span>
          {t("errors.invalid_result")} {game.message}
        </span>
        <button className="button" onClick={back.leave}>
          <ArrowLeft aria-hidden="true" />
          {back.label}
        </button>
      </div>
    );
  return (
    <Suspense
      fallback={
        <div className="replay-loading" role="status">
          <LoaderCircle className="spin" aria-hidden="true" />
          {t("replay.loading")}
        </div>
      }
    >
      <Replay game={game} {...props} />
    </Suspense>
  );
}

function read(document: ResultDocument): Game | ReviewFormatError {
  try {
    return readGame(document);
  } catch (error) {
    if (!(error instanceof ReviewFormatError)) throw error;
    console.error("The analysis result cannot be read.", error.message);
    return error;
  }
}
