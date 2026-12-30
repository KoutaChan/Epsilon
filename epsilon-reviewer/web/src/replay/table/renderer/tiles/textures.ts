import { TILE_CODES } from "@epsilon-reviewer/protocol/tiles";
import {
  CanvasTexture,
  MeshBasicMaterial,
  SRGBColorSpace,
  type Material,
} from "three";
import { tileAsset } from "../../../../ui/tileAssets.ts";

/** 牌の画像 1 枚の読み込みを待つ時間（ms）。 */
const TIMEOUT_MS = 12000;
/** 牌の絵を描き直す大きさ（px）。 */
const GLYPH = { width: 768, height: 1024 } as const;

/** 牌の記号ごとの、牌面の絵の素材。 */
export interface TileFaces {
  get(tile: string): Material;
  dispose(): void;
}

function loadImage(tile: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image(),
      timeout = setTimeout(
        () => reject(new Error(`Tile texture request timed out: ${tile}`)),
        TIMEOUT_MS,
      );
    image.onload = () => {
      clearTimeout(timeout);
      resolve(image);
    };
    image.onerror = () => {
      clearTimeout(timeout);
      reject(new Error(`Tile texture could not be loaded: ${tile}`));
    };
    image.src = tileAsset(tile);
  });
}

function faceMaterial(image: HTMLImageElement, anisotropy: number) {
  const canvas = document.createElement("canvas");
  canvas.width = GLYPH.width;
  canvas.height = GLYPH.height;
  const context = canvas.getContext("2d")!;
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, GLYPH.width, GLYPH.height);
  const map = new CanvasTexture(canvas);
  map.colorSpace = SRGBColorSpace;
  map.anisotropy = anisotropy;
  return new MeshBasicMaterial({
    map,
    transparent: true,
    alphaTest: 0.01,
    depthWrite: false,
    toneMapped: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
  });
}

/** 牌の記号ごとの画像。 */
type TileImages = ReadonlyMap<string, HTMLImageElement>;

/** 全ての牌の画像を読み込む。1 枚でも読めなければ失敗にする。 */
export async function loadTileImages(): Promise<TileImages> {
  return new Map(
    await Promise.all(
      TILE_CODES.map(async (tile) => [tile, await loadImage(tile)] as const),
    ),
  );
}

/** 牌の画像を、描画が使う大きさの素材に描き直す。 */
export function createTileFaces(
  images: TileImages,
  anisotropy: number,
): TileFaces {
  const materials = new Map(
    [...images].map(([tile, image]) => [tile, faceMaterial(image, anisotropy)]),
  );
  return {
    get: (tile) => materials.get(tile)!,
    dispose() {
      for (const material of materials.values()) {
        material.map!.dispose();
        material.dispose();
      }
    },
  };
}
