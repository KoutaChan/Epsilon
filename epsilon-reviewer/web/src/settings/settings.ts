import { deviceSetting } from "./deviceSetting.ts";

/**
 * PC の画面の卓の見せ方。sidebar は卓の右の欄に AI の候補・解析の指標・再生の操作を並べ、overlay は卓を画面
 * いっぱいに映して AI の候補を卓に重ねる。
 */
export type TableStyle = "sidebar" | "overlay";
export const TABLE_STYLES: readonly TableStyle[] = ["sidebar", "overlay"];
export const tableStyle = deviceSetting("tableStyle", TABLE_STYLES, "sidebar");

/** 損失の出し方。reward はモデルが学んだ報酬の単位、raw はモデルの出力の値のまま。 */
export type LossUnit = "reward" | "raw";
export const LOSS_UNITS: readonly LossUnit[] = ["reward", "raw"];
export const lossUnit = deviceSetting("lossUnit", LOSS_UNITS, "reward");

/** 対局者の名前。hidden では「プレイヤー n」と呼ぶ。 */
export const playerNames = deviceSetting(
  "playerNames",
  ["shown", "hidden"],
  "shown",
);

/** 縦に持った端末に、横向きにするよう案内するか。 */
export const rotateHint = deviceSetting(
  "rotateHint",
  ["shown", "dismissed"],
  "shown",
);
