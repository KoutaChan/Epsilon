import type { ModelCatalog } from "@epsilon-reviewer/protocol/model";
import type { ResultDocument } from "@epsilon-reviewer/protocol/result";
import { ArrowLeft, CircleAlert, LoaderCircle } from "lucide-react";
import { lazy, Suspense, useMemo, type ComponentProps } from "react";
import { useLanguage } from "../language/useLanguage";
import { canEvaluateScenario } from "../model/catalog.ts";
import { readGame } from "./document/readGame.ts";
import { ReviewFormatError } from "./document/shape.ts";
import type { Game } from "./document/types.ts";
import type { EvaluateScenario } from "./scenario/useScenario.ts";

const Replay = lazy(() =>
  import("./Replay").then((module) => ({ default: module.Replay })),
);

/**
 * 解析結果の画面。文書を読めなければ、読めない所を示す。
 *
 * @param document 受け取ったままの文書。形は、ここで初めて確かめる
 * @param catalog サーバのモデルの一覧。読めていなければ null で、もしもは使えない
 * @param evaluate 解析したモデルがサーバにあるときだけ使う
 */
export function ReviewView({
  document,
  catalog,
  evaluate,
  ...props
}: {
  document: ResultDocument;
  catalog: ModelCatalog | null;
  evaluate: EvaluateScenario;
} & Omit<ComponentProps<typeof Replay>, "game" | "evaluate">) {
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
      <Replay
        game={game}
        evaluate={
          catalog && canEvaluateScenario(catalog, game.model) ? evaluate : null
        }
        {...props}
      />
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
