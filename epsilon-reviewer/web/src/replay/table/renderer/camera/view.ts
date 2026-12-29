import { Vector3, type Box3, type PerspectiveCamera } from "three";

/** カメラと、その絵を映す範囲（卓の枠）の大きさ（px）。画面の点と矩形は、卓の枠の左上を原点に px で測る。 */
export interface View {
  readonly camera: PerspectiveCamera;
  readonly width: number;
  readonly height: number;
}

/** 画面の点。 */
export interface ScreenSpot {
  readonly x: number;
  readonly y: number;
}

/** 画面の矩形。 */
export interface ScreenRect extends ScreenSpot {
  readonly w: number;
  readonly h: number;
}

/** DOM の要素が画面に占める矩形。board は卓の枠の要素。 */
export function elementRect(board: Element, element: Element): ScreenRect {
  const { x, y, width: w, height: h } = element.getBoundingClientRect(),
    origin = board.getBoundingClientRect();
  return { x: x - origin.x, y: y - origin.y, w, h };
}

/** 2 つの矩形が重なるか、間が gap より狭いか。 */
export function meets(a: ScreenRect, b: ScreenRect, gap: number): boolean {
  return (
    a.x < b.x + b.w + gap &&
    a.x + a.w > b.x - gap &&
    a.y < b.y + b.h + gap &&
    a.y + a.h > b.y - gap
  );
}

/** 2 つの矩形が重なる面積。 */
export function overlap(a: ScreenRect, b: ScreenRect): number {
  return (
    Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) *
    Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y))
  );
}

const point = new Vector3();

/** 卓の点が画面に映る所。 */
export function toScreen(
  { camera, width, height }: View,
  x: number,
  y: number,
  z: number,
): ScreenSpot {
  point.set(x, y, z).project(camera);
  return { x: ((point.x + 1) * width) / 2, y: ((1 - point.y) * height) / 2 };
}

/** 点を全て囲む、いちばん小さい矩形。 */
function extent(spots: readonly ScreenSpot[]): ScreenRect {
  const xs = spots.map(({ x }) => x),
    ys = spots.map(({ y }) => y),
    x = Math.min(...xs),
    y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}

/** 卓の箱が画面に映る範囲。 */
export function screenRect(view: View, ...boxes: readonly Box3[]): ScreenRect {
  return extent(
    boxes.flatMap(({ min, max }) =>
      [min.x, max.x].flatMap((x) =>
        [min.y, max.y].flatMap((y) =>
          [min.z, max.z].map((z) => toScreen(view, x, y, z)),
        ),
      ),
    ),
  );
}

/** 画面の点に映る、高さ z の水平な面の上の卓の点。 */
export function onPlane(
  { camera, width, height }: View,
  spot: ScreenSpot,
  z: number,
): { readonly x: number; readonly y: number } {
  const { position } = camera,
    ray = point
      .set((2 * spot.x) / width - 1, 1 - (2 * spot.y) / height, 0.5)
      .unproject(camera)
      .sub(position),
    reach = (z - position.z) / ray.z;
  return { x: position.x + ray.x * reach, y: position.y + ray.y * reach };
}

/** カメラの向きは変えずに投影をずらし、絵を右へ dx、下へ dy（px）動かす。前にずらした分に足す。 */
export function slideImage(
  { camera, width, height }: View,
  dx: number,
  dy: number,
): void {
  const { elements } = camera.projectionMatrix;
  elements[8]! -= (2 * dx) / width;
  elements[9]! += (2 * dy) / height;
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

/** 卓の絵を、卓の枠の左・右・上の外まで描く幅と高さ（px）。 */
export interface Bleed {
  readonly left: number;
  readonly right: number;
  readonly top: number;
}

/**
 * 枠に合わせてあるカメラの投影を、枠の外まで広げた canvas に合わせて draw を呼び、元に戻す。枠の中の絵は変わらず、
 * 枠の外も同じカメラで続けて描ける。
 */
export function drawWidened(
  { camera, width, height }: View,
  { left, right, top }: Bleed,
  draw: () => void,
): void {
  const { projectionMatrix, projectionMatrixInverse } = camera,
    framed = projectionMatrix.clone(),
    { elements } = projectionMatrix,
    sceneWidth = width + left + right,
    sceneHeight = height + top;
  // 枠の中の正規化した座標を、広げた canvas の中の枠の場所へ写す。
  for (let column = 0; column < 16; column += 4) {
    const w = elements[column + 3]!;
    elements[column] =
      (width * elements[column]! + (left - right) * w) / sceneWidth;
    elements[column + 1] =
      (height * elements[column + 1]! - top * w) / sceneHeight;
  }
  projectionMatrixInverse.copy(projectionMatrix).invert();
  draw();
  projectionMatrix.copy(framed);
  projectionMatrixInverse.copy(framed).invert();
}
