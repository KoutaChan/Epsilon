import * as THREE from "three";
import { LAYOUT_OF, type ScreenForm } from "../../screen/screenForm.ts";
import { FRAMINGS, HUD_TOP } from "./framing.ts";
import {
  local,
  SURFACE_REFERENCE_RADIUS,
  pointBounds,
  tableDimensions,
  type Bounds,
  type TableDimensions,
} from "./projection.ts";
import type { TableScene } from "./scene.ts";
import { FELT_WIDTH, TILE_BASE_Z } from "./tableMetrics.ts";
import { PLAYER_ROW_CENTER, PLAYER_ROW_WIDTH } from "./tileLayout.ts";
import type { SeatSlot } from "./types.ts";

/** 卓を画面に収めた後の各部の位置。それぞれ .em-device の CSS 変数（px）に書く。 */
export interface Anchors {
  /** --em-hand-top: 手前の手牌の上端。 */
  readonly handTop: number;
  /** --em-playback-top: 操作バーの上端。 */
  readonly playbackTop: number;
  /** --em-review-top: 縦長の画面で、卓の下の一覧の上端。 */
  readonly reviewTop: number;
  /** --em-hud-top: ドラ表示ともしもの欄の上端。 */
  readonly hudTop: number;
}

export interface Composition {
  readonly cameraEnvelope: Readonly<Record<SeatSlot, THREE.Mesh>>;
  readonly handEnvelope: THREE.Mesh;
  readonly rowWidth: number;
  /**
   * 卓と手牌のカメラを画面に収め、各部の位置を返す。画面の大きさ・形・操作バーの高さが前と同じなら、
   * 何もせず前の位置を返す。
   *
   * @param width 卓の幅（px）
   * @param height 卓の高さ（px）
   * @param playbackHeight 操作バーの高さ（px）
   */
  fit(
    width: number,
    height: number,
    form: ScreenForm,
    playbackHeight: number,
  ): Anchors;
}

/** 手前の手牌を映すカメラの仰角（度）と、そのカメラが見る点。 */
const HAND_ELEVATION = 40;
const HAND_TARGET = new THREE.Vector3(0.22, 0, 0.72);
/** 手前の牌の幅は、自分の河の牌の幅のこの倍にする。立てた牌を読みやすくする。 */
const HAND_TO_RIVER = 1.37;
/** 手前の牌の幅の下限（px）。 */
const HAND_TILE_MINIMUM = 40;
/** 卓が使える画面の幅の割合。 */
const TABLE_WIDTH_SHARE = 0.955;
/** 卓のカメラを遠ざける 1 回の距離と、遠ざける回数の上限。 */
const DISTANCE_STEP = 0.25;
const DISTANCE_STEPS = 400;
/** 縦長の画面で、手前の手牌の下の端から卓の下の一覧までの間（px）。 */
const REVIEW_GAP = 44;

const radians = (degrees: number) => (degrees * Math.PI) / 180;

export function createComposition(
  tableScene: TableScene,
  rowWidth = PLAYER_ROW_WIDTH,
): Composition {
  const {
    camera,
    handCamera,
    landscapeFrame,
    feltSurface,
    fabricTex,
    centerGroup,
  } = tableScene;
  const { keep } = tableScene.resources;
  const riverEdge = new THREE.Vector3(),
    corner = new THREE.Vector3();
  let fitted: {
    width: number;
    height: number;
    form: ScreenForm;
    playbackHeight: number;
    anchors: Anchors;
  } | null = null;
  // 各席の河・手牌・加槓牌・ツモ牌を収める箱。
  const geometry = keep(new THREE.BoxGeometry(1, 1, 1));
  const envelope = () => new THREE.Mesh(geometry, tableScene.materials.black);
  const cameraEnvelope = {
    south: envelope(),
    east: envelope(),
    north: envelope(),
    west: envelope(),
  };
  const handEnvelope = new THREE.Mesh(
    keep(new THREE.BoxGeometry(rowWidth, 1.78, 1.48)),
    tableScene.materials.black,
  );
  handEnvelope.position.set(PLAYER_ROW_CENTER, -0.2, 0.74 + TILE_BASE_Z);

  /** 自家の河と、他家の手牌の列を収める箱を、牌の並びの大きさに合わせて置く。 */
  function placeEnvelopes(dimensions: TableDimensions) {
    const s = dimensions.opponentScale,
      front = cameraEnvelope.south;
    front.scale.set(
      5 * dimensions.pitchX + dimensions.riverWidth,
      2 * dimensions.pitchY + (4 / 3) * dimensions.riverWidth,
      dimensions.riverDepth,
    );
    front.position.set(
      dimensions.riverStart + 2.5 * dimensions.pitchX,
      -dimensions.riverRadius - dimensions.pitchY,
      TILE_BASE_Z + dimensions.riverDepth / 2,
    );
    (["north", "west", "east"] as const).forEach((seat) => {
      const m = cameraEnvelope[seat],
        p = local(seat, PLAYER_ROW_CENTER * s, -dimensions.opponentRadius),
        depth = (4 / 3) * s + 0.5;
      m.scale.set(rowWidth * s, (4 / 3) * s, depth);
      m.rotation.z = p.angle;
      m.position.set(p.x, p.y, TILE_BASE_Z + depth / 2);
    });
  }

  /** 画面に写した範囲 b の上端が画面の上から top（px）に来て、左右の真ん中が shiftLeft（px）だけ左に寄るよう、投影をずらす。 */
  function positionProjection(
    cam: THREE.PerspectiveCamera,
    b: Bounds,
    width: number,
    height: number,
    top: number,
    shiftLeft = 0,
  ) {
    cam.projectionMatrix.elements[8] =
      (b.minX + b.maxX) / 2 + (2 * shiftLeft) / width;
    cam.projectionMatrix.elements[9] = b.maxY - (1 - (2 * top) / height);
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
  }

  function fitComposition(
    width: number,
    height: number,
    form: ScreenForm,
    playbackHeight: number,
  ): Anchors {
    const framing = FRAMINGS[form];
    landscapeFrame.visible = framing.framed;
    // 手牌と副露を一列に並べても卓の縁にかからないよう、牌の列の幅に合わせて卓面を広げる。
    const dimensions = tableDimensions(LAYOUT_OF[form], rowWidth);
    const scaleTable = (expansion: number) => {
      const [feltX, feltY] = framing.felt ?? [expansion, expansion];
      landscapeFrame.scale.set(expansion, expansion, 1);
      feltSurface.position.y = -6 * expansion;
      feltSurface.scale.set(feltX, feltY, 1);
    };
    const tableExpansion = dimensions.opponentRadius / SURFACE_REFERENCE_RADIUS;
    scaleTable(tableExpansion);
    fabricTex.repeat.set(...framing.weave);
    const centerScale = dimensions.centerWidth / 5.65;
    centerGroup.scale.set(centerScale, centerScale, 1);
    placeEnvelopes(dimensions);

    const elevation = radians(framing.elevation),
      handElevation = radians(HAND_ELEVATION);
    camera.fov = framing.fov;
    camera.aspect = handCamera.aspect = width / height;
    const between = framing.gap(width, playbackHeight),
      // 手前の手牌の下に置く操作バーと、その間。
      belowHand = framing.bar.reserved ? framing.bar.gap + playbackHeight : 0,
      sideReserve = framing.side(width, height),
      availableHandWidth = framing.handWidth(width),
      available = height - framing.top - framing.bottom,
      nearRiverY = -dimensions.riverRadius - 2 * dimensions.pitchY,
      riverFaceZ = TILE_BASE_Z + dimensions.riverDepth;
    let distance = 18,
      handDistance = 14,
      tableShift = 0,
      b!: Bounds,
      hb!: Bounds;
    const setTable = () => {
      camera.position.set(
        0,
        -1 - Math.cos(elevation) * distance,
        Math.sin(elevation) * distance,
      );
      camera.lookAt(0, -1, 0);
      camera.updateMatrixWorld();
      camera.updateProjectionMatrix();
      return pointBounds(Object.values(cameraEnvelope), camera);
    };
    const setHand = () => {
      handCamera.position.set(
        HAND_TARGET.x,
        -Math.cos(handElevation) * handDistance,
        HAND_TARGET.z + Math.sin(handElevation) * handDistance,
      );
      handCamera.lookAt(HAND_TARGET);
      handCamera.updateMatrixWorld();
      handCamera.updateProjectionMatrix();
      return pointBounds([handEnvelope], handCamera);
    };
    const pixelHeight = (bounds: Bounds) =>
      ((bounds.maxY - bounds.minY) * height) / 2;
    // 卓と手牌のカメラを一緒に合わせて収める。手前の牌の大きさは河の牌から決め、画面が大きいだけでは大きくしない。
    for (let i = 0; i < DISTANCE_STEPS; i++) {
      b = setTable();
      const riverLeft = riverEdge
        .set(-dimensions.riverWidth / 2, nearRiverY, riverFaceZ)
        .project(camera).x;
      const riverRight = riverEdge
        .set(dimensions.riverWidth / 2, nearRiverY, riverFaceZ)
        .project(camera).x;
      const riverPixels = ((riverRight - riverLeft) * width) / 2;
      const handPixels = Math.min(
        availableHandWidth,
        rowWidth * Math.max(HAND_TILE_MINIMUM, riverPixels * HAND_TO_RIVER),
      );
      const handWidth = (handPixels * 2) / width;
      hb = setHand();
      for (let adjustment = 0; adjustment < 6; adjustment++) {
        const projectedWidth = hb.maxX - hb.minX;
        if (Math.abs(projectedWidth - handWidth) * width < 0.1) break;
        handDistance *= projectedWidth / handWidth;
        hb = setHand();
      }
      if (framing.column) {
        const west = pointBounds([cameraEnvelope.west], camera);
        const centeredLeft =
          ((west.minX + 1 - (b.minX + b.maxX) / 2) * width) / 2;
        tableShift = Math.min(
          framing.column.shift,
          centeredLeft - framing.column.width,
        );
      }
      const total = pixelHeight(b) + between + pixelHeight(hb) + belowHand;
      if (
        ((b.maxX - b.minX) * width) / 2 <=
          Math.min(width * TABLE_WIDTH_SHARE, width - 2 * sideReserve) &&
        total <= available &&
        (framing.column === null ||
          ((1 + (b.maxX - b.minX) / 2) * width) / 2 - tableShift <=
            width - framing.column.right)
      )
        break;
      distance += DISTANCE_STEP;
    }
    const tableHeight = pixelHeight(b),
      handHeight = pixelHeight(hb),
      total = tableHeight + between + handHeight + belowHand;
    const spare = Math.max(0, available - total);
    const tableTop = framing.top + spare * framing.spare.table;
    positionProjection(camera, b, width, height, tableTop, tableShift);
    if (framing.fill) {
      let reach = 0;
      for (const x of [-1, 1]) {
        const ray = corner
          .set(x, -1, 0.5)
          .unproject(camera)
          .sub(camera.position);
        reach = Math.max(
          reach,
          Math.abs(camera.position.x - (ray.x * camera.position.z) / ray.z),
        );
      }
      scaleTable(Math.max(tableExpansion, reach / (FELT_WIDTH / 2)));
    }
    const handTop =
      tableTop + tableHeight + between + spare * framing.spare.hand;
    positionProjection(handCamera, hb, width, height, handTop);
    return {
      handTop,
      playbackTop:
        framing.bar.below === "hand"
          ? handTop + handHeight + framing.bar.gap
          : tableTop + tableHeight + framing.bar.gap,
      reviewTop: tableTop + total + REVIEW_GAP,
      hudTop:
        framing.hudAboveTable === null
          ? HUD_TOP
          : Math.max(HUD_TOP, tableTop - framing.hudAboveTable),
    };
  }

  return {
    cameraEnvelope,
    handEnvelope,
    rowWidth,
    fit(width, height, form, playbackHeight) {
      if (
        fitted?.width !== width ||
        fitted.height !== height ||
        fitted.form !== form ||
        fitted.playbackHeight !== playbackHeight
      )
        fitted = {
          width,
          height,
          form,
          playbackHeight,
          anchors: fitComposition(width, height, form, playbackHeight),
        };
      return fitted.anchors;
    },
  };
}
