import * as THREE from "three";

export interface Disposable {
  dispose(): void;
}

/** 角の丸い正方形の輪の形。 */
export interface RingShape {
  /** 外の 1 辺。 */
  readonly size: number;
  /** 穴の 1 辺。 */
  readonly hole: number;
  /** 高さ。 */
  readonly depth: number;
  /** 外の角の丸みの半径。 */
  readonly corner: number;
  /** 穴の角の丸みの半径。 */
  readonly holeCorner: number;
  /** 面取りの幅。 */
  readonly bevel: number;
}

export interface Resources {
  /** 渡したリソースを、後でまとめて破棄する対象に加え、そのまま返す。 */
  keep<T extends Disposable>(resource: T): T;
  /** 角の丸い箱を作って親に加える。形は寸法ごとに 1 つ作って使い回す。箱は影を落とし、影を受ける。 */
  mesh(
    w: number,
    h: number,
    d: number,
    r: number,
    b: number,
    material: THREE.Material | THREE.Material[],
    x: number,
    y: number,
    z: number,
    parent: THREE.Object3D,
  ): THREE.Mesh;
  /**
   * 角の丸い正方形の輪を、底を高さ z に置いて親に加える。輪は角でも切れずに 1 周する。形は寸法ごとに 1 つ作って
   * 使い回す。輪は影を落とし、影を受ける。
   */
  ring(
    shape: RingShape,
    material: THREE.Material,
    z: number,
    parent: THREE.Object3D,
  ): THREE.Mesh;
  dispose(): void;
}

// 描画で共有するジオメトリ・マテリアル・テクスチャはここでまとめて持ち、最後に 1 回だけ破棄する。
export function createResources(): Resources {
  const owned = new Set<Disposable>();
  const geometry = new Map<string, THREE.ExtrudeGeometry>();
  const keep = <T extends Disposable>(resource: T): T => {
    owned.add(resource);
    return resource;
  };
  // 左下の隅が (x, y) で幅 w・高さ h の四角の、角を半径 r で丸めた道を path に描く。
  function trace(
    path: THREE.Path,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number,
  ) {
    path.moveTo(x + r, y);
    path.lineTo(x + w - r, y);
    path.quadraticCurveTo(x + w, y, x + w, y + r);
    path.lineTo(x + w, y + h - r);
    path.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    path.lineTo(x + r, y + h);
    path.quadraticCurveTo(x, y + h, x, y + h - r);
    path.lineTo(x, y + r);
    path.quadraticCurveTo(x, y, x + r, y);
  }
  // 道を高さ d まで押し出し、上下の辺を幅 b で面取りした形を作る。面取りは道を外へ（穴の道は穴の内へ）b だけ太らせる。
  function extrude(
    s: THREE.Shape,
    d: number,
    b: number,
    curveSegments: number,
  ) {
    const g = new THREE.ExtrudeGeometry(s, {
      depth: Math.max(0.001, d - 2 * b),
      bevelEnabled: true,
      bevelThickness: b,
      bevelSize: b,
      bevelSegments: 3,
      steps: 1,
      curveSegments,
    });
    g.translate(0, 0, b);
    return g;
  }
  function rounded(w: number, h: number, d: number, r: number, b: number) {
    const id = [w, h, d, r, b].join(",");
    const cached = geometry.get(id);
    if (cached) return cached;
    const x = -w / 2 + b,
      y = -h / 2 + b,
      ww = w - 2 * b,
      hh = h - 2 * b,
      rr = Math.max(0.001, r - b),
      s = new THREE.Shape();
    trace(s, x, y, ww, hh, rr);
    const g = extrude(s, d, b, 5);
    geometry.set(id, keep(g));
    return g;
  }
  function ring({ size, hole, depth, corner, holeCorner, bevel }: RingShape) {
    const id = ["ring", size, hole, depth, corner, holeCorner, bevel].join(",");
    const cached = geometry.get(id);
    if (cached) return cached;
    // 面取りが太らせる分だけ、外の道は内に、穴の道は外に描く。
    const outer = size - 2 * bevel,
      inner = hole + 2 * bevel,
      s = new THREE.Shape(),
      gap = new THREE.Path();
    trace(
      s,
      -outer / 2,
      -outer / 2,
      outer,
      outer,
      Math.max(0.001, corner - bevel),
    );
    trace(gap, -inner / 2, -inner / 2, inner, inner, holeCorner + bevel);
    s.holes.push(gap);
    // 輪の角は大きく映るので、箱の角より細かく刻む。
    const g = extrude(s, depth, bevel, 12);
    geometry.set(id, keep(g));
    return g;
  }
  return {
    keep,
    mesh(w, h, d, r, b, material, x, y, z, parent) {
      const m = new THREE.Mesh(rounded(w, h, d, r, b), material);
      m.position.set(x, y, z);
      m.castShadow = m.receiveShadow = true;
      parent.add(m);
      return m;
    },
    ring(shape, material, z, parent) {
      const m = new THREE.Mesh(ring(shape), material);
      m.position.z = z;
      m.castShadow = m.receiveShadow = true;
      parent.add(m);
      return m;
    },
    dispose() {
      for (const resource of owned) resource.dispose();
      owned.clear();
      geometry.clear();
    },
  };
}
