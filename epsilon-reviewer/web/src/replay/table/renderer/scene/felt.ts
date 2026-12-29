import {
  CanvasTexture,
  MeshStandardMaterial,
  RepeatWrapping,
  SRGBColorSpace,
} from "three";
import type { Resources } from "./resources.ts";

// 卓の布。小さい織り目の模様を 1 枚描き、繰り返して貼る。

/** 模様の 1 辺（px）と地の色。 */
const SIZE = 512;
const COLOR = [0x0b, 0x20, 0x3e] as const;
/** 地の色に足す、点ごとのむらの幅。 */
const GRAIN = 7;
/** 短い糸の数と、明るい糸・暗い糸の色。 */
const THREADS = 13000;
const THREAD_COLORS = ["#93b3d010", "#05132a1a"] as const;

/** 種から決まった順に 0 以上 1 未満の数を返す。どの卓も同じ模様になる。 */
function randomFrom(seed: number): () => number {
  return () => (seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296;
}

function drawWeave(): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = SIZE;
  const context = canvas.getContext("2d")!,
    image = context.createImageData(SIZE, SIZE),
    random = randomFrom(9271);
  for (let i = 0; i < image.data.length; i += 4) {
    const grain = (random() + random() - 1) * GRAIN;
    COLOR.forEach((value, channel) => {
      image.data[i + channel] = value + grain;
    });
    image.data[i + 3] = 255;
  }
  context.putImageData(image, 0, 0);
  context.lineWidth = 0.5;
  for (let i = 0; i < THREADS; i++) {
    const x = random() * SIZE,
      y = random() * SIZE;
    context.strokeStyle = THREAD_COLORS[random() > 0.5 ? 0 : 1];
    context.beginPath();
    context.moveTo(x, y);
    context.lineTo(x + 1.5, y + 0.4);
    context.stroke();
  }
  return canvas;
}

export interface Felt {
  readonly material: MeshStandardMaterial;
  /** 模様を繰り返す回数を決める。 */
  weave(x: number, y: number): void;
}

export function createFelt(keep: Resources["keep"], anisotropy: number): Felt {
  const texture = keep(new CanvasTexture(drawWeave()));
  texture.colorSpace = SRGBColorSpace;
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.anisotropy = anisotropy;
  return {
    material: keep(
      new MeshStandardMaterial({
        map: texture,
        bumpMap: texture,
        bumpScale: 0.025,
        roughness: 1,
      }),
    ),
    weave: (x, y) => texture.repeat.set(x, y),
  };
}
