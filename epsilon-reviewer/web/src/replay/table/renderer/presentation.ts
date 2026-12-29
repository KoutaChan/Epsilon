import type { Bleed } from "./camera/view.ts";

/** WebGL で描いた絵を、画面のピクセルに合わせて縮めて見せる canvas。 */
export interface Presentation {
  /** 卓の枠と、その外に描く分を合わせた所に重ねる。 */
  place(width: number, height: number, bleed: Bleed): void;
  draw(source: HTMLCanvasElement): void;
  /** 絵の代わりに、卓の枠の真ん中に文を出す。 */
  message(text: string): void;
  remove(): void;
}

export function createPresentation(
  root: HTMLElement,
  board: HTMLElement,
): Presentation {
  const canvas = document.createElement("canvas"),
    context = canvas.getContext("2d", { alpha: false })!;
  let size = { width: 0, height: 0 },
    middle = { x: 0, y: 0 };
  canvas.className = "em-physical-canvas";
  canvas.setAttribute("aria-hidden", "true");
  root.prepend(canvas);
  /** canvas のピクセル数を、画面のピクセル数に合わせる。 */
  function resize(): number {
    const density = devicePixelRatio,
      width = Math.max(1, Math.round(size.width * density)),
      height = Math.max(1, Math.round(size.height * density));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    return density;
  }
  return {
    place(width, height, { left, right, top }) {
      const frame = board.getBoundingClientRect(),
        origin = root.getBoundingClientRect();
      size = { width: width + left + right, height: height + top };
      middle = { x: left + width / 2, y: top + height / 2 };
      Object.assign(canvas.style, {
        left: frame.left - origin.left - left + "px",
        top: frame.top - origin.top - top + "px",
        width: size.width + "px",
        height: size.height + "px",
      });
    },
    draw(source) {
      resize();
      context.imageSmoothingQuality = "high";
      context.drawImage(source, 0, 0, canvas.width, canvas.height);
    },
    message(text) {
      const density = resize();
      context.fillStyle = "#0b203e";
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.fillStyle = "#c2d5e3";
      context.font = `${Math.round(14 * density)}px sans-serif`;
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(text, middle.x * density, middle.y * density);
    },
    remove: () => canvas.remove(),
  };
}
