import { client } from "./client/platform";
import { useDocumentLanguage } from "./language/useLanguage";
import { OwnerApp } from "./owner/OwnerApp";
import { SharedReview } from "./sharing/SharedReview";

/** 共有リンク（?share=<解析結果の id>）を開くのは Web 版だけ。 */
export function App() {
  useDocumentLanguage();
  const shared = client.desktop
    ? null
    : new URLSearchParams(window.location.search).get("share");
  return shared === null ? <OwnerApp /> : <SharedReview resultId={shared} />;
}
