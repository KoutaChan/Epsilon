import { ChevronDown, Cpu, RefreshCw } from "lucide-react";
import { errorText, modelLabel } from "../language/format.ts";
import { useLanguage } from "../language/useLanguage";
import { modelKey, usableModels } from "./catalog.ts";
import type { Models } from "./useModels.ts";

/**
 * その人数の牌譜を解析するモデルを選ぶ欄。選べないモデルは、押せない項目として並べる。
 *
 * @param onlySeats ほかの人数のモデルを並べないか
 * @param disabled 選べなくするか
 */
export function ModelSelect({
  models: { catalog, selected, select },
  id,
  seats,
  label,
  onlySeats = false,
  disabled = false,
}: {
  models: Models;
  id: string;
  seats: number;
  label: string;
  onlySeats?: boolean;
  disabled?: boolean;
}) {
  const { t } = useLanguage();
  const chosen = selected(seats);
  const ready = catalog.status === "ready";
  const usable = ready ? usableModels(catalog.value, seats) : [];
  const listed = ready
    ? catalog.value.models.filter(
        (model) => !onlySeats || model.seats === seats,
      )
    : [];
  return (
    <div className="model-control">
      <label className="filled-field">
        <Cpu aria-hidden="true" />
        <span>
          <span className="field-label">{label}</span>
          <select
            id={id}
            value={chosen ? modelKey(chosen) : ""}
            disabled={!ready || disabled}
            onChange={(event) => select(event.target.value)}
            aria-describedby={`${id}-status`}
          >
            <option value="">
              {t(
                catalog.status === "loading" ? "model.loading" : "model.select",
              )}
            </option>
            {listed.map((model) => {
              const enabled = usable.includes(model);
              const name = modelLabel(model);
              return (
                <option
                  key={modelKey(model)}
                  value={modelKey(model)}
                  disabled={!enabled}
                >
                  {enabled
                    ? name
                    : t("model.unavailableOption", { model: name })}
                </option>
              );
            })}
          </select>
        </span>
        <ChevronDown aria-hidden="true" />
      </label>
      <div
        id={`${id}-status`}
        className={`model-feedback ${catalog.status === "error" ? "error" : ""}`}
        role="status"
      >
        {catalog.status === "error" && (
          <>
            {errorText(catalog.error, t)}
            <button className="text-button" onClick={catalog.reload}>
              <RefreshCw />
              {t("common.retry")}
            </button>
          </>
        )}
        {ready && usable.length === 0 && t("model.empty")}
      </div>
    </div>
  );
}
