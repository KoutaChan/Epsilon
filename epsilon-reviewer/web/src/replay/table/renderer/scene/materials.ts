import {
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  type Material,
} from "three";
import type { Resources } from "./resources.ts";

/** 牌の本体の素材。字のある側と背の側で違う。素材が 2 つなら、平らな面と側面に分けて使う。 */
export interface TileBodyMaterials {
  readonly front: Material | Material[];
  readonly back: Material;
}

export interface TableMaterials {
  /** ふつうの牌と、本体だけを灰色にしたツモ切りの牌。 */
  readonly tile: TileBodyMaterials;
  readonly tsumogiri: TileBodyMaterials;
  /** 卓の枠の縁と、縁に沿う細い線。 */
  readonly rail: Material;
  readonly trim: Material;
  /** 中央の表示の台。 */
  readonly case: Material;
  /** 卓面の下と、中央の台の下の黒い底。 */
  readonly black: Material;
}

export function createMaterials(keep: Resources["keep"]): TableMaterials {
  const glazed = (
    color: number,
    roughness: number,
    clearcoat: number,
    clearcoatRoughness: number,
  ) =>
    keep(
      new MeshPhysicalMaterial({
        color,
        roughness,
        clearcoat,
        clearcoatRoughness,
      }),
    );
  const metal = (color: number, roughness: number, metalness: number) =>
    keep(new MeshStandardMaterial({ color, roughness, metalness }));
  const grayFace = glazed(0x858b92, 0.4, 0.2, 0.35),
    gray = glazed(0x68717b, 0.48, 0.12, 0.4);
  return {
    tile: {
      front: glazed(0xf4f4ec, 0.25, 0.6, 0.23),
      back: glazed(0x70c7e2, 0.28, 0.65, 0.22),
    },
    tsumogiri: { front: [grayFace, gray], back: gray },
    rail: keep(
      new MeshPhysicalMaterial({
        color: 0x30373e,
        roughness: 0.35,
        metalness: 0.25,
        clearcoat: 0.25,
      }),
    ),
    trim: metal(0x73808c, 0.3, 0.6),
    case: metal(0x48535f, 0.43, 0.28),
    black: keep(
      new MeshPhysicalMaterial({
        color: 0x050e19,
        roughness: 0.55,
        clearcoat: 0,
        specularIntensity: 0.12,
        envMapIntensity: 0.02,
      }),
    ),
  };
}
