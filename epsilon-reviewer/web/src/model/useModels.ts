import type {
  CatalogModel,
  ModelCatalog,
} from "@epsilon-reviewer/protocol/model";
import { useState } from "react";
import { client } from "../client/platform";
import { useResource, type Resource } from "../ui/useResource.ts";
import { modelFor } from "./catalog.ts";

/** 使えるモデルの一覧と、利用者が選んだモデル。 */
export interface Models {
  readonly catalog: Resource<ModelCatalog>;
  /** その人数の牌譜を解析するモデル。一覧を読む前と、使えるモデルが無いときは undefined。 */
  selected(seats: number): CatalogModel | undefined;
  /** モデルを modelKey の値で選ぶ。そのモデルの人数の牌譜を、次からそのモデルで解析する。 */
  select(key: string): void;
}

export function useModels(): Models {
  const [choices, setChoices] = useState<readonly string[]>([]);
  const catalog = useResource(
    (signal) => client.send("models", {}, { signal }),
    [],
  );
  return {
    catalog,
    selected: (seats) =>
      catalog.status === "ready"
        ? modelFor(catalog.value, seats, choices)
        : undefined,
    select: (key) => setChoices((others) => [key, ...others]),
  };
}
