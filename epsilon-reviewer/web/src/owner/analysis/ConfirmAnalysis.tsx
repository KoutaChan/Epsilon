import type {
  ModelInfo,
  RecordSummary,
} from "@epsilon-reviewer/protocol/model";
import { ArrowLeft, ArrowRight, Check, LoaderCircle } from "lucide-react";
import { useState } from "react";
import { playerName, seatName } from "../../language/format.ts";
import { useLanguage } from "../../language/useLanguage";
import { ModelSelect } from "../../model/ModelSelect";
import type { Models } from "../../model/useModels.ts";

/** 解析を始める前の画面。解析するモデルと、解析結果で最初に見る席を選ぶ。席は、東 1 局の風で呼ぶ。 */
export function ConfirmAnalysis({
  record: { source, names, roundCount },
  models,
  busy,
  onBack,
  onStart,
}: {
  record: RecordSummary;
  models: Models;
  busy: boolean;
  onBack: () => void;
  onStart: (model: ModelInfo, seat: number) => void;
}) {
  const { t } = useLanguage();
  const [viewed, setViewed] = useState(0);
  const seats = names.length;
  const model = models.selected(seats);
  return (
    <section className="content-card confirm-card">
      <button className="text-button" disabled={busy} onClick={onBack}>
        <ArrowLeft />
        {t("common.back")}
      </button>
      <h2>{t("confirm.title")}</h2>
      <p className="record-caption">
        {t("confirm.summary", {
          source: t(`source.${source}`),
          count: roundCount,
        })}
      </p>
      <ModelSelect
        models={models}
        id="confirm-model"
        seats={seats}
        label={t("model.label")}
      />
      <fieldset className="player-options">
        <legend>{t("confirm.view")}</legend>
        <div>
          {names.map((name, seat) => (
            <button
              type="button"
              key={seat}
              aria-pressed={seat === viewed}
              onClick={() => setViewed(seat)}
            >
              <span>{seatName(seat, { dealer: 0, seats }, t)}</span>
              <strong>{playerName(name, seat, t)}</strong>
              {seat === viewed && <Check />}
            </button>
          ))}
        </div>
        <p>{t("confirm.allPlayers", { count: seats })}</p>
      </fieldset>
      <div className="confirm-footer">
        <p>{t("confirm.saved")}</p>
        <button
          className="button primary"
          onClick={() => model && onStart(model, viewed)}
          disabled={busy || !model}
        >
          {busy ? (
            <LoaderCircle className="spin" />
          ) : (
            <>
              {t("home.analyse")}
              <ArrowRight />
            </>
          )}
        </button>
      </div>
    </section>
  );
}
