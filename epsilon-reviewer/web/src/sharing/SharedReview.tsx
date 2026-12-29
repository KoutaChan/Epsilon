import { ArrowLeft, CircleAlert, LoaderCircle } from "lucide-react";
import { ApiError } from "../client/errors.ts";
import { client } from "../client/platform";
import { errorText } from "../language/format.ts";
import { useLanguage } from "../language/useLanguage";
import { canEvaluateScenario } from "../model/catalog.ts";
import { ReviewView } from "../replay/ReviewView";
import { LanguageSelect } from "../ui/SettingSelects";
import { useResource } from "../ui/useResource.ts";
import "./sharing.css";

const HOME = "./";

/** 共有リンクで開いた解析結果の画面。取り込みも履歴も無い。 */
export function SharedReview({ resultId }: { resultId: string }) {
  const { t } = useLanguage();
  const review = useResource(
    async (signal) => {
      const [document, catalog] = await Promise.all([
        client.send("sharedResult", { resultId }, { signal }),
        // モデルの一覧を読めなくても、もしもが使えないだけで解析結果は開く。
        client.send("models", {}, { signal }).catch(() => null),
      ]);
      const evaluable =
        catalog !== null && canEvaluateScenario(catalog, document.model);
      return { document, evaluable };
    },
    [resultId],
  );
  if (review.status === "ready")
    return (
      <ReviewView
        document={review.value.document}
        initialSeat={0}
        evaluate={
          review.value.evaluable
            ? (query, signal) =>
                client.send(
                  "sharedScenario",
                  { resultId, ...query },
                  { signal },
                )
            : null
        }
        onShare={null}
        back={{
          label: t("common.home"),
          leave: () => window.location.assign(HOME),
        }}
      />
    );
  return (
    <main className="shared-review-state">
      <div className="shared-review-language">
        <LanguageSelect />
      </div>
      <section
        className="shared-review-message"
        aria-label={t("share.pageTitle")}
      >
        {review.status === "loading" ? (
          <div role="status">
            <LoaderCircle className="spin" aria-hidden="true" />
            <h1>{t("share.loadingReview")}</h1>
          </div>
        ) : (
          <>
            <div role="alert">
              <CircleAlert aria-hidden="true" />
              <h1>{t("share.unavailable")}</h1>
              <p>{errorText(review.error, t)}</p>
            </div>
            <div className="shared-review-actions">
              {!isMissing(review.error) && (
                <button className="button" onClick={review.reload}>
                  {t("common.retry")}
                </button>
              )}
              <a className="button primary" href={HOME}>
                <ArrowLeft aria-hidden="true" />
                {t("common.home")}
              </a>
            </div>
          </>
        )}
      </section>
    </main>
  );
}

/** 共有された解析結果が無いために開けないのか。読み直しても開けない。 */
function isMissing(error: unknown): boolean {
  return error instanceof ApiError && error.code === "share_not_found";
}
