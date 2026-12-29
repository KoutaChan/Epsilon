import { Group, Mesh, PlaneGeometry } from "three";
import { BACK } from "../../../../ui/tileAssets.ts";
import { TILE_DEPTH, TILE_GLYPH, TILE_HEIGHT } from "../geometry/metrics.ts";
import type { TableMaterials } from "../scene/materials.ts";
import type { Resources } from "../scene/resources.ts";
import type { TileFaces } from "./textures.ts";

/** 牌 1 枚の見せ方。 */
export interface TileLook {
  /** 牌の記号。BACK なら伏せた牌。 */
  readonly face: string;
  /** 寝かせた牌を起こす角度（ラジアン）。90° で、見る人に牌面か背を向けて立つ。 */
  readonly tilt?: number;
  readonly tsumogiri?: boolean;
}

/** 牌の背の層の厚み。 */
const BACK_LAYER = 0.17;
/** 伏せた牌で下に来る、字のある側の層の厚み。 */
const FRONT_LAYER = 0.43;
/** 上の層を下の層に沈める長さ。 */
const LAYER_OVERLAP = 0.008;
const CORNER = 0.065;
const BEVEL = { lower: 0.02, upper: 0.028 } as const;
/** 字の板を牌面から沈める長さ。 */
const GLYPH_INSET = 0.004;

/** 牌を作る関数を返す。牌の幅は 1 で、置いた所の真ん中が原点、底が z = 0。 */
export function createTileMaker(
  { keep, box }: Resources,
  materials: TableMaterials,
  faces: Pick<TileFaces, "get">,
): (look: TileLook) => Group {
  const glyphGeometry = keep(
    new PlaneGeometry(TILE_GLYPH.width, TILE_GLYPH.height),
  );
  return ({ face, tilt = 0, tsumogiri = false }) => {
    const faceDown = face === BACK,
      { front, back } = tsumogiri ? materials.tsumogiri : materials.tile,
      split = faceDown ? FRONT_LAYER : BACK_LAYER,
      size = { width: 1, height: TILE_HEIGHT, corner: CORNER },
      lower = box(
        { ...size, depth: split, bevel: BEVEL.lower },
        faceDown ? front : back,
      ),
      upper = box(
        { ...size, depth: TILE_DEPTH - split, bevel: BEVEL.upper },
        faceDown ? back : front,
      ),
      body = new Group();
    upper.position.z = split - LAYER_OVERLAP;
    body.add(lower, upper);
    if (!faceDown) {
      const glyph = new Mesh(glyphGeometry, faces.get(face));
      glyph.position.z = TILE_DEPTH - GLYPH_INSET;
      body.add(glyph);
    }
    if (tilt) {
      const side = faceDown ? -1 : 1;
      body.rotation.x = side * tilt;
      body.position.set(
        0,
        side * (TILE_DEPTH / 2) * Math.sin(tilt),
        (TILE_HEIGHT / 2) * Math.sin(tilt),
      );
    }
    const tile = new Group();
    tile.add(body);
    return tile;
  };
}
