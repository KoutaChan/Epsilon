import { DirectionalLight, HemisphereLight, type Light } from "three";
import type { Resources } from "./resources.ts";

// 卓と手前の手牌は別のシーンで、照明も別々に持つ。どの光も左右で対称になる。

/** 影を作る範囲（光から見た左右・上下の端と、手前・奥の面までの距離）。 */
interface ShadowVolume {
  readonly right: number;
  readonly top: number;
  readonly far: number;
}

function castShadow(
  light: DirectionalLight,
  keep: Resources["keep"],
  mapSize: number,
  { right, top, far }: ShadowVolume,
  normalBias: number,
) {
  const { shadow } = light;
  light.castShadow = true;
  keep(shadow);
  shadow.mapSize.set(mapSize, mapSize);
  Object.assign(shadow.camera, {
    left: -right,
    right,
    top,
    bottom: -top,
    near: 1,
    far,
  });
  shadow.bias = -0.0001;
  shadow.normalBias = normalBias;
}

/**
 * 卓のシーンの光。主な光は真上の少し奥から当てるので、影は手前へまっすぐ短く落ちる。影を落とさない補助光を手前の
 * 左と右の上から同じ強さで当て、牌の手前と横の面を照らす。
 */
export function createTableLights(keep: Resources["keep"]): Light[] {
  const sky = new HemisphereLight(0xf0f7ff, 0x283d53, 2.6);
  sky.position.set(0, 0, 1);
  const key = new DirectionalLight(0xfff8e9, 2.44);
  key.position.set(0, 10, 38);
  castShadow(key, keep, 2048, { right: 22, top: 22, far: 85 }, 0.017);
  key.shadow.radius = 2;
  const fills = [-1, 1].map((side) => {
    const fill = new DirectionalLight(0xbad9ff, 0.45);
    fill.position.set(14 * side, -15, 22);
    return fill;
  });
  return [sky, key, ...fills];
}

/** 手前の手牌のシーンの光。真正面の上から当てる光の影を作る範囲は、手牌の列の幅を覆う。 */
export function createHandLights(keep: Resources["keep"]): Light[] {
  const sky = new HemisphereLight(0xf2f8ff, 0x30455a, 2.5);
  sky.position.set(0, 0, 1);
  const front = new DirectionalLight(0xfff8ed, 2.27);
  front.position.set(0, -8, 18);
  castShadow(front, keep, 1024, { right: 12.5, top: 7, far: 40 }, 0.018);
  return [sky, front];
}
