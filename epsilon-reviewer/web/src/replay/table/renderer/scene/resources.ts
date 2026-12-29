import { ExtrudeGeometry, Mesh, Path, Shape, type Material } from "three";

export interface Disposable {
  dispose(): void;
}

/** 角の丸い箱。底は z = 0 に置く。 */
export interface BoxShape {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  /** 角の丸みの半径。 */
  readonly corner: number;
  /** 上下の辺の面取りの幅。 */
  readonly bevel: number;
}

/** 角の丸い正方形の輪。底は z = 0 に置く。 */
export interface RingShape {
  /** 外と穴の 1 辺。 */
  readonly size: number;
  readonly hole: number;
  readonly depth: number;
  /** 外の角と、穴の角の丸みの半径。 */
  readonly corner: number;
  readonly holeCorner: number;
  readonly bevel: number;
}

/** 描画で共有する GPU のリソース。最後に 1 回だけ、まとめて破棄する。 */
export interface Resources {
  /** リソースを、後で破棄する物に加えて、そのまま返す。 */
  keep<T extends Disposable>(resource: T): T;
  /** 影を落とし、影を受ける箱を作る。形は寸法ごとに 1 つ作って使い回す。 */
  box(shape: BoxShape, material: Material | Material[]): Mesh;
  /** 影を落とし、影を受ける輪を作る。形は寸法ごとに 1 つ作って使い回す。 */
  ring(shape: RingShape, material: Material): Mesh;
  dispose(): void;
}

/** 面取りで削る分を引いても、角に残す丸みの半径。 */
const MINIMUM_CORNER = 0.001;

export function createResources(): Resources {
  const owned = new Set<Disposable>(),
    geometries = new Map<string, ExtrudeGeometry>();
  function keep<T extends Disposable>(resource: T): T {
    owned.add(resource);
    return resource;
  }
  function solid(
    shape: BoxShape | RingShape,
    build: () => ExtrudeGeometry,
    material: Material | Material[],
  ): Mesh {
    const key = JSON.stringify(shape),
      geometry = geometries.get(key) ?? keep(build());
    geometries.set(key, geometry);
    const mesh = new Mesh(geometry, material);
    mesh.castShadow = mesh.receiveShadow = true;
    return mesh;
  }
  return {
    keep,
    box: (shape, material) => solid(shape, () => boxGeometry(shape), material),
    ring: (shape, material) =>
      solid(shape, () => ringGeometry(shape), material),
    dispose() {
      for (const resource of owned) resource.dispose();
      owned.clear();
      geometries.clear();
    },
  };
}

function boxGeometry({ width, height, depth, corner, bevel }: BoxShape) {
  const outline = roundedRect(
    new Shape(),
    width - 2 * bevel,
    height - 2 * bevel,
    Math.max(MINIMUM_CORNER, corner - bevel),
  );
  return extrude(outline, depth, bevel, 5);
}

function ringGeometry(shape: RingShape) {
  // 面取りは道を外へ（穴の道は穴の内へ）太らせるので、その分だけ外の道は内に、穴の道は外に描く。
  const { size, hole, depth, corner, holeCorner, bevel } = shape,
    outer = size - 2 * bevel,
    inner = hole + 2 * bevel,
    outline = roundedRect(
      new Shape(),
      outer,
      outer,
      Math.max(MINIMUM_CORNER, corner - bevel),
    );
  outline.holes.push(roundedRect(new Path(), inner, inner, holeCorner + bevel));
  // 輪の角は大きく映るので、箱の角より細かく刻む。
  return extrude(outline, depth, bevel, 12);
}

/** 原点を中心にした、角を半径 r で丸めた四角の道を描く。 */
function roundedRect<P extends Path>(path: P, w: number, h: number, r: number) {
  const right = w / 2,
    top = h / 2;
  path.moveTo(-right + r, -top);
  path.lineTo(right - r, -top);
  path.quadraticCurveTo(right, -top, right, -top + r);
  path.lineTo(right, top - r);
  path.quadraticCurveTo(right, top, right - r, top);
  path.lineTo(-right + r, top);
  path.quadraticCurveTo(-right, top, -right, top - r);
  path.lineTo(-right, -top + r);
  path.quadraticCurveTo(-right, -top, -right + r, -top);
  return path;
}

/** 道を高さ depth まで押し出し、上下の辺を面取りする。 */
function extrude(
  outline: Shape,
  depth: number,
  bevel: number,
  curveSegments: number,
) {
  const geometry = new ExtrudeGeometry(outline, {
    depth: Math.max(0.001, depth - 2 * bevel),
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 3,
    steps: 1,
    curveSegments,
  });
  geometry.translate(0, 0, bevel);
  return geometry;
}
