import type * as THREE from "three";

/** 卓の絵を、卓の枠の左・右・上の外まで描く幅と高さ（px）。 */
export interface Bleed {
  readonly left: number;
  readonly right: number;
  readonly top: number;
}

/**
 * 卓の枠に合わせてあるカメラの投影を、枠の左・右・上の外まで広げた canvas に合わせる。枠の中の絵は変えず、枠の外も
 * 同じカメラで続けて描ける。返す関数を呼ぶと、投影を元に戻す。
 *
 * @param width 卓の枠の幅（px）
 * @param height 卓の枠の高さ（px）
 */
export function widenProjection(
  camera: THREE.Camera,
  width: number,
  height: number,
  { left, right, top }: Bleed,
): () => void {
  if (!left && !right && !top) return () => {};
  const projection = camera.projectionMatrix.clone(),
    inverse = camera.projectionMatrixInverse.clone();
  const sceneWidth = width + left + right,
    sceneHeight = height + top;
  // 枠の中の正規化した座標を、広げた canvas の中の枠の場所へ写す。
  const scaleX = width / sceneWidth,
    shiftX = (left - right) / sceneWidth,
    scaleY = height / sceneHeight,
    shiftY = -top / sceneHeight;
  const e = camera.projectionMatrix.elements;
  for (let column = 0; column < 4; column++) {
    const w = e[column * 4 + 3]!;
    e[column * 4] = scaleX * e[column * 4]! + shiftX * w;
    e[column * 4 + 1] = scaleY * e[column * 4 + 1]! + shiftY * w;
  }
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  return () => {
    camera.projectionMatrix.copy(projection);
    camera.projectionMatrixInverse.copy(inverse);
  };
}
