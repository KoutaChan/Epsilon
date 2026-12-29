import type { ImportedRecord } from "@epsilon-reviewer/protocol/model";
import { ArrowRight, Link, LoaderCircle, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { client } from "../../client/platform";
import { useLanguage } from "../../language/useLanguage";
import { ModelSelect } from "../../model/ModelSelect";
import { usableModels } from "../../model/catalog.ts";
import type { Models } from "../../model/useModels.ts";

/** 選べる牌譜のファイルの拡張子（mjai・天鳳の XML・雀魂と、それを gzip にした物）。 */
const RECORD_FILE_TYPES =
  ".jsonl,.mjson,.mjai,.gz,.xml,.json,.bin,.dat,.majsoul";
/** 牌譜の人数。 */
const SEAT_COUNTS = [4, 3];

/**
 * 牌譜を取り込む欄。天鳳の URL か、選ぶかドロップしたファイルから取り込む。使えるモデルが 2 つ以上ある人数では、
 * 解析に使うモデルを先に選べる。
 *
 * @param onImport 取り込みを渡す。渡された側が始める
 */
export function ImportCard({
  busy,
  models,
  onImport,
}: {
  busy: boolean;
  models: Models;
  onImport: (load: () => Promise<ImportedRecord>) => void;
}) {
  const { t } = useLanguage();
  const [url, setUrl] = useState("");
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const { catalog } = models;
  const choosable =
    catalog.status === "ready"
      ? SEAT_COUNTS.filter((seats) => usableModels(catalog.value, seats)[1])
      : [];
  const importFile = (file: File | undefined) => {
    if (file && !busy) onImport(() => client.importFile(file));
  };
  return (
    <section
      className={`import-card ${dragging ? "dragging" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        importFile(event.dataTransfer.files[0]);
      }}
    >
      <h2>{t("home.title")}</h2>
      <p className="section-copy">{t("home.description")}</p>
      <form
        onSubmit={(event) => {
          event.preventDefault();
          onImport(() => client.send("importTenhou", { url: url.trim() }));
        }}
      >
        <label className="filled-field">
          <Link aria-hidden="true" />
          <span>
            <span className="field-label">{t("home.url")}</span>
            <input
              type="url"
              value={url}
              onChange={(event) => setUrl(event.target.value)}
              placeholder={t("home.urlPlaceholder")}
              autoComplete="off"
              required
            />
          </span>
        </label>
        <button
          className="button primary import-submit"
          disabled={busy || !url.trim()}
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
      </form>
      <div className="file-row">
        <button
          className="button secondary"
          onClick={() => fileInput.current!.click()}
          disabled={busy}
        >
          <Upload />
          {t("home.file")}
        </button>
        <small>{t("home.formats")}</small>
        <input
          ref={fileInput}
          type="file"
          accept={RECORD_FILE_TYPES}
          hidden
          onChange={(event) => {
            importFile(event.target.files?.[0]);
            // 同じファイルをもう一度選んでも、change が起きるようにする。
            event.currentTarget.value = "";
          }}
        />
      </div>
      {choosable.map((seats) => (
        <ModelSelect
          key={seats}
          models={models}
          id={`home-model-${seats}`}
          seats={seats}
          label={t("model.labelSeats", { seats })}
          onlySeats
        />
      ))}
    </section>
  );
}
