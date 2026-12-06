import {
  TILE_BASE_Z,
  TILE_DEPTH,
  LANDSCAPE_RIVER_SCALE,
} from "./tableMetrics.ts";
import * as THREE from "three";
import type { Composition } from "./composition.ts";
import {
  local,
  projectPoint,
  screenBounds,
  tableDimensions,
  type ScreenRect,
} from "./projection.ts";
import type { TableScene } from "./scene.ts";
import { tileData, type DrawAnnotation } from "./tiles.ts";
import {
  concealedTileX,
  layoutPlayerRow,
  PLAYER_ROW_CENTER,
} from "./tileLayout.ts";
import type { Layout, SeatSlot, TableHost } from "./types.ts";

const closedHandDrawX = concealedTileX(13, true, layoutPlayerRow([]).handLeft);
/** 名札が避ける他家の手牌の列を、いくつの矩形に区切るか。 */
const HAND_PIECES = 12;

export interface Labels {
  /** ツモ牌のラベルを牌の位置に合わせる。ツモ牌が届く動きの間は毎フレーム呼ぶ。 */
  animate(): void;
  /**
   * ツモ牌のラベルと名札を置き、候補欄の上端を決める。名札は、画面の形か名前が変わったときだけ置き直す。
   *
   * @param handTop 手前の手牌の上端（px）
   */
  update(
    width: number,
    height: number,
    layout: Layout,
    sidebar: boolean,
    uiScale: number,
    handTop: number,
    draws: readonly DrawAnnotation[],
  ): void;
}

export function createLabels(
  host: TableHost,
  tableScene: TableScene,
  composition: Composition,
): Labels {
  const { camera, handCamera } = tableScene;
  const { cameraEnvelope, handEnvelope, rowWidth } = composition;
  const { board, device, dora: doraElement, playerLabels } = host;
  const vector = new THREE.Vector3();
  let width = 0,
    height = 0,
    annotations: readonly DrawAnnotation[] = [],
    mode: Layout = "desktop",
    sidebar = false,
    placed = "";
  const project = (p: THREE.Vector3, cam: THREE.Camera = camera) =>
    projectPoint(p, cam, width, height);
  /** DOM の要素が卓の左上から見てどこにあるか。 */
  const domBox = (el: Element): ScreenRect => {
    const b = el.getBoundingClientRect(),
      hostRect = board.getBoundingClientRect();
    return {
      x: b.x - hostRect.x,
      y: b.y - hostRect.y,
      w: b.width,
      h: b.height,
    };
  };
  function drawLabelPosition(
    rect: ScreenRect,
    seat: SeatSlot,
    labelWidth: number,
    labelHeight: number,
  ) {
    let x = rect.x + rect.w / 2,
      y = rect.y + rect.h + 5;
    // ラベルはツモ牌の手前に置き、同じ列の副露から離す。
    if (seat === "north") {
      x = rect.x - labelWidth / 2 - 5;
      y = rect.y + (rect.h - labelHeight) / 2;
    } else if (seat === "east") {
      y = rect.y - labelHeight - 5;
    }
    return {
      x: Math.max(labelWidth / 2 + 3, Math.min(width - labelWidth / 2 - 3, x)),
      y: Math.max(3, Math.min(height - labelHeight - 3, y)),
    };
  }
  function layoutAnnotations() {
    for (const a of annotations) {
      const { seat, foreground } = tileData(a.group);
      const rect = screenBounds(
        [a.group],
        foreground ? handCamera : camera,
        width,
        height,
      );
      const p = drawLabelPosition(
        rect,
        seat,
        a.element.offsetWidth,
        a.element.offsetHeight,
      );
      a.element.style.left = p.x + "px";
      a.element.style.top = p.y + "px";
    }
  }
  function layoutPlayerLabels(u: number) {
    const bounds = (objects: readonly THREE.Object3D[], cam = camera) =>
      screenBounds(objects, cam, width, height);
    const boxes: Record<SeatSlot, ScreenRect> = {
      south: bounds([handEnvelope], handCamera),
      north: bounds([cameraEnvelope.north]),
      west: bounds([cameraEnvelope.west]),
      east: bounds([cameraEnvelope.east]),
    };
    // 名札が避ける場所は、今の牌の枚数によらず、河とツモ枠が最も広がったときの範囲で取る。
    const projectedBox = (
      w: number,
      h: number,
      d: number,
      seat: SeatSlot,
      x: number,
      y: number,
      z: number,
      cam: THREE.Camera = camera,
    ): ScreenRect => {
      let left = Infinity,
        top = Infinity,
        right = -Infinity,
        bottom = -Infinity;
      for (const dx of [-w / 2, w / 2])
        for (const dy of [-h / 2, h / 2])
          for (const dz of [0, d]) {
            const q = local(seat, x + dx, y + dy);
            const p = project(vector.set(q.x, q.y, z + dz), cam);
            left = Math.min(left, p.x);
            right = Math.max(right, p.x);
            top = Math.min(top, p.y);
            bottom = Math.max(bottom, p.y);
          }
      return { x: left, y: top, w: right - left, h: bottom - top };
    };
    const dimensions = tableDimensions(mode, rowWidth),
      blocked: ScreenRect[] = [boxes.south];
    // 他家の手牌の列は斜めに映り、列全体を囲む矩形は牌の無い卓面まで覆うので、列を短く区切った矩形で避ける。
    const s = dimensions.opponentScale,
      piece = (rowWidth * s) / HAND_PIECES;
    for (const seat of ["north", "west", "east"] as const)
      for (let i = 0; i < HAND_PIECES; i++)
        blocked.push(
          projectedBox(
            piece,
            (4 / 3) * s,
            (4 / 3) * s + 0.5,
            seat,
            PLAYER_ROW_CENTER * s - (rowWidth * s) / 2 + (i + 0.5) * piece,
            -dimensions.opponentRadius,
            TILE_BASE_Z,
          ),
        );
    for (const seat of ["south", "east", "north", "west"] as const) {
      for (let i = 0; i < 18; i++)
        blocked.push(
          projectedBox(
            dimensions.riverWidth,
            (dimensions.riverWidth * 4) / 3,
            TILE_DEPTH * (mode === "landscape" ? LANDSCAPE_RIVER_SCALE : 1),
            seat,
            dimensions.riverStart + (i % 6) * dimensions.pitchX,
            -dimensions.riverRadius - Math.floor(i / 6) * dimensions.pitchY,
            TILE_BASE_Z,
          ),
        );
      if (seat !== "south")
        for (const lift of [0, 0.5]) {
          const b = projectedBox(
            dimensions.opponentScale,
            TILE_DEPTH * dimensions.opponentScale,
            (4 / 3) * dimensions.opponentScale,
            seat,
            closedHandDrawX * dimensions.opponentScale,
            -dimensions.opponentRadius,
            TILE_BASE_Z + lift,
          );
          const p = drawLabelPosition(b, seat, 42, 22);
          blocked.push({ x: p.x - 21, y: p.y, w: 42, h: 22 });
        }
    }
    blocked.push({
      x: boxes.south.x,
      y: boxes.south.y - 29,
      w: boxes.south.w,
      h: 29,
    });
    const dora = domBox(doraElement),
      bar = host.playback(),
      playback = bar ? domBox(bar) : { x: 0, y: height, w: 0, h: 0 };
    blocked.push(dora);
    // もしもの欄は開いたときにドラ表示と左右対称の所に出るので、閉じている間も空けておく。
    if (mode !== "portrait")
      blocked.push({
        x: width - dora.x - dora.w,
        y: dora.y,
        w: dora.w,
        h: dora.h,
      });
    for (const element of host.controls) blocked.push(domBox(element));
    const intersects = (a: ScreenRect, b: ScreenRect) =>
      a.x < b.x + b.w + 2 &&
      a.x + a.w > b.x - 2 &&
      a.y < b.y + b.h + 2 &&
      a.y + a.h > b.y - 2;
    const overlap = (a: ScreenRect, b: ScreenRect) =>
      Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) *
      Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
    // 見ている席の名札を先に置き、ほかの席の名札はその残りから選ぶ。三人打ちの空いた席の名札は置かない。
    for (const seat of ["south", "north", "west", "east"] as const) {
      const el = playerLabels[seat];
      if (el.hidden) continue;
      const b = boxes[seat],
        vertical = mode === "portrait" && (seat === "west" || seat === "east"),
        labelH = vertical
          ? 92
          : mode === "desktop"
            ? 26 * u
            : mode === "landscape" && seat === "south"
              ? 18
              : 20;
      // デスクトップの画面では名前を省略せず、名札の幅を中身に合わせる。
      el.style.width = "";
      el.style.height = labelH + "px";
      const labelW = vertical
        ? 12
        : mode === "desktop"
          ? el.offsetWidth
          : mode === "portrait" && seat === "north"
            ? 80
            : mode === "portrait"
              ? 100
              : seat === "north"
                ? 90
                : 108;
      if (mode !== "desktop") el.style.width = labelW + "px";
      let targets: (readonly [number, number])[] = [];
      if (seat === "north")
        targets =
          mode === "portrait"
            ? [
                [playback.x + 4, playback.y + 52],
                [8, b.y - 24],
                [width - labelW - 8, b.y - 24],
              ]
            : [
                [b.x + b.w / 2 - labelW / 2, b.y - labelH - 8],
                [
                  Math.max(dora.x + dora.w + 8, b.x - labelW - 24),
                  b.y + b.h / 2 - labelH / 2,
                ],
                [b.x + b.w + 32, b.y + b.h / 2 - labelH / 2],
                [width / 2 - labelW / 2, b.y + b.h + 8],
                [width - labelW - 8, 8],
                [dora.x + dora.w + 8, 8],
              ];
      if (seat === "west")
        targets =
          mode === "portrait"
            ? [
                [8, b.y - 34],
                [8, b.y + b.h + 8],
                [8, b.y - 50],
              ]
            : [
                // 横長の画面と Sidebar の卓は狭く、手牌の左に名札の入る幅が無いので、左上（ドラ表示の下）に置く。
                ...(mode === "landscape" || sidebar
                  ? [[8, dora.y + dora.h + 8] as const]
                  : []),
                [b.x - labelW - 10, b.y + b.h / 2 - labelH / 2],
                [b.x - labelW - 10, b.y + b.h * 0.75 - labelH / 2],
                [b.x - labelW - 10, b.y + b.h * 0.25 - labelH / 2],
                // 左が画面の端でふさがっているときは、手牌の列の卓の内側（手前の端の近く）か、列の上か下に置く。
                [b.x + b.w + 10, b.y + b.h * 0.75 - labelH / 2],
                [b.x + b.w / 2 - labelW / 2, b.y - labelH - 8],
                [b.x + b.w / 2 - labelW / 2, b.y + b.h + 8],
              ];
      if (seat === "east")
        targets =
          mode === "portrait"
            ? [
                [width - labelW - 8, b.y - 12],
                [width - labelW - 8, b.y + b.h + 8],
                [width - labelW - 8, b.y - 50],
              ]
            : [
                // Sidebar の卓は狭く、手牌の右に名札の入る幅が無いので、右上（もしもの欄の場所の下）に置く。
                ...(sidebar
                  ? [[width - labelW - 8, dora.y + dora.h + 8] as const]
                  : []),
                [b.x + b.w + 10, b.y + b.h / 2 - labelH / 2],
                [b.x + b.w + 10, b.y + b.h * 0.75 - labelH / 2],
                [b.x + b.w + 10, b.y + b.h * 0.25 - labelH / 2],
                // 右がもしもの欄や画面の端でふさがっているときは、手牌の列の下か上か、卓の内側に置く。
                [b.x + b.w / 2 - labelW / 2, b.y + b.h + 8],
                [b.x + b.w / 2 - labelW / 2, b.y - labelH - 8],
                [b.x - labelW - 10, b.y + b.h * 0.75 - labelH / 2],
              ];
      if (seat === "south")
        targets = [
          // PC の画面では、Modern は手牌の下の操作バーの横に、Sidebar は手牌の下の左の端（画面の下の端）に置く。
          ...(mode !== "desktop"
            ? []
            : sidebar
              ? [[b.x, height - labelH - 8] as const]
              : [
                  [
                    playback.x + playback.w + 16,
                    playback.y + playback.h / 2 - labelH / 2,
                  ] as const,
                  [
                    playback.x - labelW - 16,
                    playback.y + playback.h / 2 - labelH / 2,
                  ] as const,
                ]),
          [b.x, b.y + b.h + 4],
          [b.x + labelW + 24, b.y + b.h + 4],
          [width / 2 - labelW / 2, b.y + b.h + 4],
        ];
      if (vertical)
        targets = [
          [seat === "west" ? 2 : width - 14, b.y + b.h / 2 - labelH / 2],
        ];
      const candidates = targets
        .flatMap(([x, y]) =>
          [0, -8, 8, -16, 16, -24, 24].map((dy) => [x, y + dy] as const),
        )
        .map(
          ([x, y]): ScreenRect => ({
            x: Math.max(
              vertical ? 2 : 6,
              Math.min(width - labelW - (vertical ? 2 : 6), x),
            ),
            y: Math.max(4, Math.min(height - labelH - 4, y)),
            w: labelW,
            h: labelH,
          }),
        );
      // Sidebar の手牌の囲みは牌の手前に余白を持ち、手牌の下の名札はその余白に重なってよい。
      const avoid =
        mode === "desktop" && sidebar && seat === "south"
          ? blocked.filter((r) => r !== boxes.south)
          : blocked;
      // どこも空いていなければ、ほかの物と重なる面積がいちばん小さい所に置く。
      const covered = (p: ScreenRect) =>
        avoid.reduce((sum, r) => sum + overlap(p, r), 0);
      const chosen =
        candidates.find((p) => !avoid.some((r) => intersects(p, r))) ??
        candidates.reduce((best, p) => (covered(p) < covered(best) ? p : best));
      // デスクトップの画面では、立直の印で名札が広がっても手牌の側へ伸びないよう、手牌に近い側の端で留める。
      const anchorRight =
        mode === "desktop" && chosen.x + chosen.w / 2 < b.x + b.w / 2;
      el.style.left = anchorRight ? "auto" : chosen.x + "px";
      el.style.right = anchorRight
        ? width - chosen.x - chosen.w + "px"
        : "auto";
      el.style.top = chosen.y + "px";
      blocked.push(chosen);
    }
  }
  function placeCandidates(u: number, handTop: number) {
    // 卓の左に重ねる候補欄は、上家（左の席）の名札より下に置き、卓の投影は動かさない。横長の小さな画面で手牌の上に
    // 十分な高さが無いときも、見出しが画面の上で切れないようにする。
    if (mode === "portrait" || (mode === "desktop" && sidebar)) return;
    const name = domBox(playerLabels.west),
      top =
        mode === "desktop"
          ? Math.max(height * 0.35, name.y + name.h + 12 * u)
          : Math.max(
              4,
              Math.min(
                name.y + name.h + 6,
                handTop - (host.candidates()?.offsetHeight ?? 0) - 8,
              ),
            );
    device.style.setProperty("--em-action-candidates-top", top + "px");
  }
  return {
    animate: layoutAnnotations,
    update(w, h, layout, sidebarLayout, uiScale, handTop, draws) {
      width = w;
      height = h;
      mode = layout;
      sidebar = sidebarLayout;
      annotations = draws;
      layoutAnnotations();
      // 名札は、画面の形か名前が変わったときだけ置き直す。局面ごとに動かさない。
      const key = [
        w,
        h,
        layout,
        sidebarLayout,
        uiScale,
        handTop,
        ...Object.values(playerLabels).map(
          (el) =>
            `${el.hidden}:${el.querySelector(".em-player-name")?.textContent ?? ""}`,
        ),
      ].join("|");
      if (key !== placed) {
        placed = key;
        layoutPlayerLabels(uiScale);
      }
      placeCandidates(uiScale, handTop);
    },
  };
}
