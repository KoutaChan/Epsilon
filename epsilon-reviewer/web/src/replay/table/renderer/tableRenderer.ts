import * as THREE from "three";
import { widenProjection } from "./bleed.ts";
import { createComposition, type Anchors } from "./composition.ts";
import { createLabels } from "./labels.ts";
import { createTableScene } from "./scene.ts";
import {
  handTargets,
  riverTargets,
  sameTargets,
  scoreTargets,
} from "./targets.ts";
import { loadTileTextures } from "./textures.ts";
import {
  createTileLayer,
  positionDrawArrival,
  type TileFrame,
} from "./tiles.ts";
import type {
  TableEvents,
  TableFrame,
  TableHost,
  TableRenderer,
  TableTargets,
} from "./types.ts";

/** ツモ牌が届くアニメーションの長さ（ms）。 */
const ARRIVAL_MS = 300;
/** 描画するピクセル数の上限（縦 × 横）。 */
const PIXEL_BUDGET = 12000000;

// 局面は呼び出し元から受け取ったものを書き換えずに使う。ここで持つのは GPU のリソースと表示用の canvas だけ。
export function createTableRenderer(
  host: TableHost,
  rowWidth: number,
  events: TableEvents,
): TableRenderer {
  const { root, board, device } = host;
  const renderer = new THREE.WebGLRenderer({
    alpha: true,
    antialias: true,
    powerPreference: "low-power",
  });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.setClearColor(0x07121e, 1);

  const presentation = document.createElement("canvas");
  const context = presentation.getContext("2d", { alpha: false })!;
  presentation.className = "em-physical-canvas";
  presentation.setAttribute("aria-hidden", "true");
  root.prepend(presentation);

  const table = createTableScene(renderer);
  const composition = createComposition(table, rowWidth);
  const labels = createLabels(host, table, composition);
  const textures = loadTileTextures(renderer, schedule, reportError);
  const tiles = createTileLayer(table, textures, rowWidth);
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let current: TableFrame | null = null;
  let tileFrame: TileFrame | null = null;
  let anchors: Anchors | null = null;
  let disposed = false,
    lost = false,
    raf = 0;
  // 卓の枠の大きさと、その外に描く分を合わせた canvas の大きさ（px）。
  let width = 0,
    height = 0,
    sceneWidth = 0,
    sceneHeight = 0,
    arrival: THREE.Group | null = null,
    arrivalStart = 0;
  let densityQuery: MediaQueryList;
  // もしもの欄と、卓の左に重ねる候補欄の大きさが変わったら、名札と候補欄を置き直す。
  const overlayObserver = new ResizeObserver(schedule);
  let observedOverlays: readonly (HTMLElement | null)[] = [],
    emittedTargets: TableTargets | null = null;

  function reportError(error: unknown) {
    events.onError(error instanceof Error ? error : new Error(String(error)));
  }

  /** 表示用の canvas を、卓の枠とその外に描く分を合わせた所に重ねる。 */
  function placePresentation() {
    const { left, top } = current!.bleed;
    const frame = board.getBoundingClientRect(),
      origin = root.getBoundingClientRect();
    presentation.style.left = frame.left - origin.left - left + "px";
    presentation.style.top = frame.top - origin.top - top + "px";
    presentation.style.width = sceneWidth + "px";
    presentation.style.height = sceneHeight + "px";
  }

  function resizePresentation() {
    const scale = devicePixelRatio;
    const w = Math.max(1, Math.round(sceneWidth * scale));
    const h = Math.max(1, Math.round(sceneHeight * scale));
    if (presentation.width !== w || presentation.height !== h) {
      presentation.width = w;
      presentation.height = h;
    }
    return scale;
  }

  function render() {
    if (arrival && reducedMotion.matches) {
      positionDrawArrival(arrival, 0);
      arrival = null;
    }
    if (arrival) {
      const progress = Math.min(
        1,
        (performance.now() - arrivalStart) / ARRIVAL_MS,
      );
      positionDrawArrival(arrival, 1 - progress);
      if (progress < 1) raf = requestAnimationFrame(render);
      else {
        arrival = null;
        // ツモ牌が届いた位置で、手牌の当たり判定を作り直す。
        emitTargets();
      }
    }
    // 描く間だけ、卓の枠に合わせてある投影を、枠の外まで広げた canvas に合わせる。
    const narrow = [table.camera, table.handCamera].map((camera) =>
      widenProjection(camera, width, height, current!.bleed),
    );
    renderer.autoClear = true;
    renderer.render(table.scene, table.camera);
    renderer.autoClear = false;
    renderer.clearDepth();
    renderer.render(table.handScene, table.handCamera);
    renderer.autoClear = true;
    for (const restore of narrow) restore();
    resizePresentation();
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";
    context.drawImage(
      renderer.domElement,
      0,
      0,
      presentation.width,
      presentation.height,
    );
    root.dataset.ready = "true";
  }

  function writeAnchors(next: Anchors) {
    if (next === anchors) return;
    anchors = next;
    device.style.setProperty("--em-hand-top", next.handTop + "px");
    device.style.setProperty("--em-playback-top", next.playbackTop + "px");
    device.style.setProperty("--em-review-top", next.reviewTop + "px");
    device.style.setProperty("--em-hud-top", next.hudTop + "px");
  }

  function sync() {
    if (!current || lost) return;
    width = board.clientWidth;
    height = board.clientHeight;
    if (!width || !height) return;
    const { left, right, top } = current.bleed;
    sceneWidth = width + left + right;
    sceneHeight = height + top;
    placePresentation();
    const ratio = Math.min(
      Math.max(3, Math.min(4, devicePixelRatio * 1.5)),
      Math.sqrt(PIXEL_BUDGET / (sceneWidth * sceneHeight)),
      renderer.capabilities.maxTextureSize / sceneWidth,
      renderer.capabilities.maxTextureSize / sceneHeight,
    );
    if (renderer.getPixelRatio() !== ratio) renderer.setPixelRatio(ratio);
    renderer.setSize(sceneWidth, sceneHeight, false);
    // 牌はドラ表示（供託・本場を含む）の矩形に入れない。大きさは画面に置かれた要素から測る。上家と下家の名札は、
    // 卓の枠の外に見えている所（絵を描き足す幅と同じ）まで使える。
    const hudRect = host.dora.getBoundingClientRect(),
      boardRect = board.getBoundingClientRect();
    writeAnchors(
      composition.fit(
        width,
        height,
        current.form,
        host.playback()?.offsetHeight ?? 0,
        current.uiScale,
        hudRect.width && hudRect.height
          ? {
              left: hudRect.x - boardRect.x,
              width: hudRect.width,
              height: hudRect.height,
            }
          : null,
        {
          left,
          right,
          tag: labels.sideTagRoom(current.form, current.uiScale),
        },
      ),
    );
    board.setAttribute("aria-busy", String(textures.pending > 0));
    if (textures.pending) {
      const scale = resizePresentation();
      context.fillStyle = "#0b203e";
      context.fillRect(0, 0, presentation.width, presentation.height);
      context.fillStyle = "#c2d5e3";
      context.font = Math.round(14 * scale) + "px sans-serif";
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(
        current.labels.loadingTiles,
        (left + width / 2) * scale,
        (top + height / 2) * scale,
      );
      return;
    }
    const frame = tiles.update(current, anchors!.slots, anchors!.handLine);
    tileFrame = frame;
    if (frame.rebuilt) {
      // 前のツモ牌がまだ届く途中なら、届いた位置に置く。その席を作り直したなら、その牌はもう消えている。
      if (arrival) positionDrawArrival(arrival, 0);
      arrival = frame.arrival;
      arrivalStart = performance.now();
    }
    watchOverlays();
    labels.update(
      width,
      height,
      current.form,
      current.uiScale,
      anchors!.handTop,
      anchors!.slots,
      current.scenarioPlace,
    );
    table.paintDisplay(current);
    render();
    emitTargets();
  }

  function watchOverlays() {
    const overlays = [host.panel(), host.candidates()];
    overlays.forEach((overlay, index) => {
      const previous = observedOverlays[index] ?? null;
      if (overlay === previous) return;
      if (previous) overlayObserver.unobserve(previous);
      if (overlay) overlayObserver.observe(overlay);
    });
    observedOverlays = overlays;
  }

  // 当たり判定は、形が変わったときだけ送る。
  function emitTargets() {
    if (!current || !tileFrame) return;
    const targets: TableTargets | null = current.targets
      ? {
          rivers: riverTargets(tileFrame.river, table.camera, width, height),
          hands: handTargets(tileFrame.hand, table.handCamera, width, height),
          scores: scoreTargets(
            table.display,
            table.camera,
            width,
            height,
            current.viewSeat,
            current.snapshot.players.length,
          ),
        }
      : null;
    if (sameTargets(targets, emittedTargets)) return;
    emittedTargets = targets;
    events.onTargets(targets);
  }

  function schedule() {
    if (disposed) return;
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => {
      try {
        sync();
      } catch (error) {
        reportError(error);
      }
    });
  }

  function watchDensity() {
    densityQuery = matchMedia("(resolution: " + devicePixelRatio + "dppx)");
    densityQuery.addEventListener("change", densityChanged, { once: true });
  }
  function densityChanged() {
    watchDensity();
    schedule();
  }
  function contextLost(event: Event) {
    event.preventDefault();
    lost = true;
    cancelAnimationFrame(raf);
    reportError(new Error("The graphics context was lost. Reopen the table."));
  }
  function contextRestored() {
    lost = false;
    schedule();
  }

  watchDensity();
  const resizeObserver = new ResizeObserver(schedule);
  resizeObserver.observe(board);
  renderer.domElement.addEventListener("webglcontextlost", contextLost);
  renderer.domElement.addEventListener("webglcontextrestored", contextRestored);

  return {
    update(frame) {
      current = frame;
      schedule();
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      overlayObserver.disconnect();
      densityQuery.removeEventListener("change", densityChanged);
      renderer.domElement.removeEventListener("webglcontextlost", contextLost);
      renderer.domElement.removeEventListener(
        "webglcontextrestored",
        contextRestored,
      );
      textures.dispose();
      table.resources.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      presentation.remove();
      delete root.dataset.ready;
    },
  };
}
