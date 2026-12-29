import { useReplay } from "../ReplayContext.ts";

/** 選んだ所の編集の中身を、編集している局面と一緒に渡す。 */
export function useEditing() {
  const editing = useReplay().scenario.editing!;
  return { ...editing, original: editing.base.table };
}
