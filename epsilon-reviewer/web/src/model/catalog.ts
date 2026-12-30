import type {
  CatalogModel,
  ModelCatalog,
  ModelKey,
} from "@epsilon-reviewer/protocol/model";

/** モデルのリビジョン 1 つを表す文字列。 */
export function modelKey({ modelId, revision }: ModelKey): string {
  return JSON.stringify([modelId, revision]);
}

/** その人数の牌譜を解析できるモデル。 */
export function usableModels(
  { models }: ModelCatalog,
  seats: number,
): readonly CatalogModel[] {
  return models.filter((model) => model.available && model.seats === seats);
}

/**
 * その人数の牌譜を解析するモデル。利用者が選んだモデル、既定のモデル、一覧の順に、初めに見つかった使えるモデル。
 *
 * @param choices 利用者が選んだモデル（modelKey の値、新しく選んだ順）
 */
export function modelFor(
  catalog: ModelCatalog,
  seats: number,
  choices: readonly string[],
): CatalogModel | undefined {
  const usable = new Map(
    usableModels(catalog, seats).map((model) => [modelKey(model), model]),
  );
  const preferred = [
    ...choices,
    ...catalog.defaultModels.map(modelKey),
    ...usable.keys(),
  ];
  return usable.get(preferred.find((key) => usable.has(key)) ?? "");
}

/**
 * 解析結果のもしもに、サーバが答えられるか。サーバは、解析したバージョンのモデルが使えればそれで、使えなければ、その
 * モデルの一覧で最後のバージョンで答える。
 *
 * @param written 解析したモデル
 */
export function canEvaluateScenario(
  { models }: ModelCatalog,
  written: ModelKey,
): boolean {
  const revisions = models.filter(({ modelId }) => modelId === written.modelId);
  return (
    revisions.some(
      ({ available, revision }) => available && revision === written.revision,
    ) || revisions.at(-1)?.available === true
  );
}
