import {
  ACESFilmicToneMapping,
  PCFSoftShadowMap,
  SRGBColorSpace,
  WebGLRenderer,
} from "three";
import { createCompositionFitter } from "./camera/composition.ts";
import { framingOf } from "./camera/framing.ts";
import { drawWidened, type View } from "./camera/view.ts";
import { DIMENSIONS } from "./geometry/dimensions.ts";
import { createLabels } from "./labels/labels.ts";
import { createPresentation } from "./presentation.ts";
import { createTableScene } from "./scene/tableScene.ts";
import { tableTargets } from "./targets.ts";
import type { Arrival } from "./tiles/seatTiles.ts";
import {
  createTileFaces,
  loadTileImages,
  type TileFaces,
} from "./tiles/textures.ts";
import {
  createTileLayer,
  type PlacedTiles,
  type TileLayer,
} from "./tiles/tileLayer.ts";
import type {
  TableEvents,
  TableFrame,
  TableHost,
  TableRenderer,
  TableTargets,
} from "./types.ts";

/** ツモ牌が届く動きの長さ（ms）。 */
const ARRIVAL_MS = 300;
/** 描くピクセル数の上限（縦 × 横）。 */
const PIXEL_BUDGET = 12000000;

function createWebGL(): WebGLRenderer {
  const webgl = new WebGLRenderer({
    alpha: true,
    antialias: true,
    powerPreference: "low-power",
  });
  webgl.outputColorSpace = SRGBColorSpace;
  webgl.toneMapping = ACESFilmicToneMapping;
  webgl.toneMappingExposure = 1.05;
  webgl.shadowMap.enabled = true;
  webgl.shadowMap.type = PCFSoftShadowMap;
  webgl.setClearColor(0x07121e, 1);
  return webgl;
}

/**
 * 卓を描く。局面は受け取ったまま使い、書き換えない。描き直すのは、局面か画面の大きさか、重ねる欄の大きさが変わった
 * ときと、ツモ牌が届く間だけ。
 *
 * @param host 描画が使う要素。操作バー・もしもの欄・候補の欄のほかは、もう付いていること
 * @param span 自家の列を置く幅（対局でいちばん長い列を置く幅）
 */
export function createTableRenderer(
  host: TableHost,
  span: number,
  events: TableEvents,
): TableRenderer {
  const root = host.root.current!,
    board = host.board.current!,
    { style } = host.device.current!,
    webgl = createWebGL(),
    anisotropy = webgl.capabilities.getMaxAnisotropy(),
    presentation = createPresentation(root, board),
    scene = createTableScene(anisotropy),
    fitter = createCompositionFitter(
      scene.table.camera,
      scene.hand.camera,
      span,
    ),
    labels = createLabels(host),
    reducedMotion = matchMedia("(prefers-reduced-motion: reduce)"),
    aborter = new AbortController();
  let frame: TableFrame | null = null,
    /** 前にカメラを合わせた画面。 */
    views: { readonly table: View; readonly hand: View } | null = null,
    faces: TileFaces | null = null,
    layer: TileLayer | null = null,
    placed: PlacedTiles | null = null,
    arrival: { readonly move: Arrival; readonly start: number } | null = null,
    lost = false,
    scheduled = 0,
    /** 最後に送ったもしもの当たり判定。 */
    sent: TableTargets | null = null;

  /** 次の描画の機会に run を 1 回だけ動かす。前の予約は取り消す。 */
  function request(run: () => void) {
    cancelAnimationFrame(scheduled);
    scheduled = requestAnimationFrame(() => {
      try {
        run();
      } catch (error) {
        fail(error);
      }
    });
  }
  const refresh = () => request(sync);

  function fail(error: unknown) {
    if (aborter.signal.aborted) return;
    events.onError(error instanceof Error ? error : new Error(String(error)));
  }

  /** 画面と重なる要素の大きさを測ってカメラを合わせ、変わった席の牌を置き直して描く。 */
  function sync() {
    const { clientWidth: width, clientHeight: height } = board;
    if (!frame || lost || !width || !height) return;
    const { screen } = frame,
      outer = screen.frame,
      table = { camera: scene.table.camera, width, height };
    views = { table, hand: { camera: scene.hand.camera, width, height } };
    resize(width + outer.left + outer.right, height + outer.top);
    presentation.place(width, height, outer);
    const hud = host.dora.current!.getBoundingClientRect(),
      composition = fitter.fit({
        width,
        height,
        screen,
        playbackHeight: host.playback.current?.offsetHeight ?? 0,
        hud:
          hud.width && hud.height
            ? {
                left: hud.x - board.getBoundingClientRect().x,
                width: hud.width,
                height: hud.height,
              }
            : null,
        tagRoom: labels.sideRoom(screen),
      });
    style.setProperty("--em-playback-top", composition.playbackTop + "px");
    style.setProperty("--em-review-top", composition.reviewTop + "px");
    style.setProperty("--em-hud-top", composition.hudTop + "px");
    board.setAttribute("aria-busy", String(layer === null));
    if (!layer) {
      presentation.message(frame.labels.loadingTiles);
      return;
    }
    scene.shape(
      DIMENSIONS[screen.layout],
      framingOf(screen).surface,
      composition.expansion,
    );
    scene.display.paint(frame);
    placed = layer.update(frame, composition);
    if (placed.rebuilt) {
      // 前のツモ牌がまだ届く途中なら、届いた所に置く。
      arrival?.move(0);
      arrival = placed.arrival && {
        move: placed.arrival,
        start: performance.now(),
      };
    }
    watchOverlays();
    labels.update(table, composition, screen);
    draw();
    sendTargets();
  }

  function resize(width: number, height: number) {
    const { maxTextureSize } = webgl.capabilities,
      ratio = Math.min(
        Math.max(3, Math.min(4, devicePixelRatio * 1.5)),
        Math.sqrt(PIXEL_BUDGET / (width * height)),
        maxTextureSize / width,
        maxTextureSize / height,
      );
    if (webgl.getPixelRatio() !== ratio) webgl.setPixelRatio(ratio);
    webgl.setSize(width, height, false);
  }

  /** 今の牌を描く。ツモ牌が届く間は、届くまで描き続ける。 */
  function draw() {
    if (arrival) {
      const elapsed = (performance.now() - arrival.start) / ARRIVAL_MS,
        remaining = reducedMotion.matches ? 0 : Math.max(0, 1 - elapsed);
      arrival.move(remaining);
      if (remaining > 0) request(draw);
      else {
        arrival = null;
        // 届いた位置で、手牌の当たり判定を作り直す。
        sendTargets();
      }
    }
    // 卓と手前の手牌は別々のシーンで、手牌を卓の絵の上に重ねる。
    const outer = frame!.screen.frame;
    webgl.autoClear = true;
    drawWidened(views!.table, outer, () =>
      webgl.render(scene.table.scene, scene.table.camera),
    );
    webgl.autoClear = false;
    webgl.clearDepth();
    drawWidened(views!.hand, outer, () =>
      webgl.render(scene.hand.scene, scene.hand.camera),
    );
    presentation.draw(webgl.domElement);
    root.dataset.ready = "true";
  }

  function sendTargets() {
    if (!frame || !views || !placed) return;
    const targets = frame.targets
      ? tableTargets(views, placed, scene.display.screen, frame)
      : null;
    if (
      targets?.screen === sent?.screen &&
      JSON.stringify(targets) === JSON.stringify(sent)
    )
      return;
    sent = targets;
    events.onTargets(targets);
  }

  // もしもの欄と、卓に重ねる候補欄の大きさが変わったら、名札と候補欄を置き直す。
  const overlays = new ResizeObserver(refresh);
  let watched: readonly (HTMLElement | null)[] = [];
  function watchOverlays() {
    const next = [host.panel.current, host.candidates.current];
    for (const old of watched)
      if (old && !next.includes(old)) overlays.unobserve(old);
    for (const overlay of next)
      if (overlay && !watched.includes(overlay)) overlays.observe(overlay);
    watched = next;
  }

  /** 画面のピクセル密度が変わるたびに描き直す。 */
  function watchDensity() {
    matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener(
      "change",
      () => {
        watchDensity();
        refresh();
      },
      { once: true, signal: aborter.signal },
    );
  }

  const boardSize = new ResizeObserver(refresh);
  boardSize.observe(board);
  watchDensity();
  const { signal } = aborter;
  webgl.domElement.addEventListener(
    "webglcontextlost",
    (event) => {
      event.preventDefault();
      lost = true;
      cancelAnimationFrame(scheduled);
      fail(new Error("The graphics context was lost. Reopen the table."));
    },
    { signal },
  );
  webgl.domElement.addEventListener(
    "webglcontextrestored",
    () => {
      lost = false;
      // 牌の画像が読めていなければ、戻っても描けない。
      if (layer) events.onRestored();
      refresh();
    },
    { signal },
  );
  loadTileImages()
    .then((images) => {
      if (signal.aborted) return;
      faces = createTileFaces(images, anisotropy);
      layer = createTileLayer(scene, faces, span);
      refresh();
    })
    .catch(fail);

  return {
    update(next) {
      frame = next;
      refresh();
    },
    dispose() {
      aborter.abort();
      cancelAnimationFrame(scheduled);
      boardSize.disconnect();
      overlays.disconnect();
      faces?.dispose();
      scene.resources.dispose();
      webgl.dispose();
      webgl.forceContextLoss();
      presentation.remove();
      delete root.dataset.ready;
    },
  };
}
