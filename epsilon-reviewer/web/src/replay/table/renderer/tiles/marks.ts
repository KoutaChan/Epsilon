import {
  CanvasTexture,
  Mesh,
  MeshBasicMaterial,
  PlaneGeometry,
  RingGeometry,
} from "three";
import { TILE_HEIGHT } from "../geometry/metrics.ts";
import type { MeldTile } from "../geometry/rows.ts";
import type { Resources } from "../scene/resources.ts";

// 牌の下の卓面に敷く、平らな印と影。大きさは牌の幅が 1。

/** 接地の影の画像を貼る板。牌の形をぼかして、この大きさに広げてある。 */
const SHADOW = { width: 1.14, height: 1.48 } as const;
/** 自家の副露の影が、牌の手前の辺から手前へ出る長さと、左右へ出る長さ。 */
const GROUND_SHADOW = { front: 0.2, side: 0.06 } as const;
/** 印と影を敷く高さ。 */
const HEIGHTS = { shadow: 0.075, discard: 0.08, draw: 0.09 } as const;

export interface Marks {
  /** 他家のツモ牌のまわりの輪。 */
  draw(tile: number): Mesh;
  /** 最後の打牌の下の印。 */
  discard(tile: number): Mesh;
  /** 副露の牌 1 枚の、接地の影。 */
  contact(tile: number): Mesh;
  /**
   * 自家の副露ごとの、暗い卓面でも置いた牌に見えるよう、牌の下から手前へ少し出る影。加槓で足した牌には、縦の牌の
   * 奥の卓面まで影が広がらないよう、別の影を敷く。
   */
  ground(melds: readonly MeldTile[], tile: number): Mesh[];
}

function shadowTexture(): CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 160;
  const context = canvas.getContext("2d")!;
  context.filter = "blur(5px)";
  context.fillStyle = "#0009";
  context.beginPath();
  context.roundRect(12, 12, 104, 136, 10);
  context.fill();
  return new CanvasTexture(canvas);
}

export function createMarks({ keep }: Resources): Marks {
  const ringGeometry = keep(new RingGeometry(0.69, 0.72, 40)),
    ringMaterial = keep(
      new MeshBasicMaterial({
        color: 0xa7e8f9,
        transparent: true,
        opacity: 0.75,
        depthWrite: false,
      }),
    ),
    discardGeometry = keep(new PlaneGeometry(1.07, 1.4)),
    discardMaterial = keep(
      new MeshBasicMaterial({
        color: 0xffd67a,
        transparent: true,
        opacity: 0.6,
      }),
    ),
    shadowGeometry = keep(new PlaneGeometry(SHADOW.width, SHADOW.height)),
    shadow = keep(shadowTexture()),
    shadowMaterial = (opacity: number) =>
      keep(
        new MeshBasicMaterial({
          map: shadow,
          transparent: true,
          opacity,
          depthWrite: false,
          toneMapped: false,
        }),
      ),
    contactMaterial = shadowMaterial(0.38),
    groundMaterial = shadowMaterial(0.85);
  return {
    draw(tile) {
      const ring = new Mesh(ringGeometry, ringMaterial);
      ring.scale.set(tile, tile * 1.15, 1);
      ring.position.z = HEIGHTS.draw;
      return ring;
    },
    discard(tile) {
      const mark = new Mesh(discardGeometry, discardMaterial);
      mark.scale.set(tile, tile, 1);
      mark.position.z = HEIGHTS.discard;
      return mark;
    },
    contact(tile) {
      const contact = new Mesh(shadowGeometry, contactMaterial);
      contact.scale.set(tile, tile, 1);
      contact.position.z = HEIGHTS.shadow;
      return contact;
    },
    ground(melds, tile) {
      const groups = new Map<object, MeldTile[]>();
      for (const placed of melds) {
        const key = placed.added ? placed : placed.meld;
        groups.set(key, [...(groups.get(key) ?? []), placed]);
      }
      return [...groups.values()].map((group) => {
        const across = (placed: MeldTile) =>
            ((placed.sideways ? TILE_HEIGHT : 1) / 2) * tile,
          deep = (placed: MeldTile) =>
            ((placed.sideways ? 1 : TILE_HEIGHT) / 2) * tile,
          side = GROUND_SHADOW.side * tile,
          left = Math.min(...group.map((p) => p.x - across(p))) - side,
          right = Math.max(...group.map((p) => p.x + across(p))) + side,
          front =
            Math.min(...group.map((p) => p.y - deep(p))) -
            GROUND_SHADOW.front * tile,
          back = Math.max(...group.map((p) => p.y + deep(p))),
          ground = new Mesh(shadowGeometry, groundMaterial);
        ground.scale.set(
          (right - left) / SHADOW.width,
          (back - front) / SHADOW.height,
          1,
        );
        ground.position.set(
          (left + right) / 2,
          (front + back) / 2,
          HEIGHTS.shadow,
        );
        return ground;
      });
    },
  };
}
