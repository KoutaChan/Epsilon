import * as THREE from "three";
import type { Resources } from "./resources.ts";

/**
 * 卓のシーンの光。半球光と、影を落とす主な光と、影を落とさない補助光 2 つを返す。主な光は真上の少し奥から当てるので、
 * 影は手前へまっすぐ短く落ちる。補助光は手前の左と右の上から同じ強さで当て、牌の手前と横の面を照らす。どの光も卓の
 * 左右で対称になる。
 */
export function createTableLights(keep: Resources["keep"]): THREE.Light[] {
  const hemi = new THREE.HemisphereLight(0xf0f7ff, 0x283d53, 2.6);
  hemi.position.set(0, 0, 1);
  const key = new THREE.DirectionalLight(0xfff8e9, 2.44);
  key.position.set(0, 10, 38);
  key.castShadow = true;
  keep(key.shadow);
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, {
    left: -22,
    right: 22,
    top: 22,
    bottom: -22,
    near: 1,
    far: 85,
  });
  key.shadow.bias = -0.0001;
  key.shadow.normalBias = 0.017;
  key.shadow.radius = 2;
  const fills = [-1, 1].map((side) => {
    const fill = new THREE.DirectionalLight(0xbad9ff, 0.45);
    fill.position.set(14 * side, -15, 22);
    return fill;
  });
  return [hemi, key, ...fills];
}

/**
 * 手前の手牌のシーンの光。半球光と、真正面の上から当てて影を落とす光を返す。光は左右で対称になり、影を作る範囲は
 * 手牌の列の幅を覆う。
 */
export function createHandLights(keep: Resources["keep"]): THREE.Light[] {
  const hemi = new THREE.HemisphereLight(0xf2f8ff, 0x30455a, 2.5);
  hemi.position.set(0, 0, 1);
  const front = new THREE.DirectionalLight(0xfff8ed, 2.27);
  front.position.set(0, -8, 18);
  front.castShadow = true;
  keep(front.shadow);
  front.shadow.mapSize.set(1024, 1024);
  Object.assign(front.shadow.camera, {
    left: -12.5,
    right: 12.5,
    top: 7,
    bottom: -7,
    near: 1,
    far: 40,
  });
  front.shadow.normalBias = 0.018;
  front.shadow.bias = -0.0001;
  return [hemi, front];
}
