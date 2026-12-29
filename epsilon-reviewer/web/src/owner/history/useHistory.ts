import type { HistoryList } from "@epsilon-reviewer/protocol/model";
import { api } from "../../client/platform";
import { useResource, type Resource } from "../../ui/useResource";

export function useHistory(): Resource<HistoryList> {
  return useResource((signal) => api.history(signal), []);
}
