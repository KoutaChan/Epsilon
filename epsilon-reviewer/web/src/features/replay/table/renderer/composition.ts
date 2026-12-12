import * as THREE from "three";
import { LAYOUT_OF, type ScreenForm } from "../../screen/screenForm.ts";
import { FRAMINGS } from "./framing.ts";
import { TAG_CLEARANCE } from "./nameTags.ts";
import {
  local,
  pointBounds,
  screenExtent,
  tableDimensions,
  type Bounds,
  type OpponentSlot,
  type ScreenRect,
  type TableDimensions,
} from "./projection.ts";
import type { TableScene } from "./scene.ts";
import {
  DRAW_LIFT,
  FELT_CORNER,
  FELT_SIZE,
  HAND_FACE_LIFT,
  HAND_TILE_REACH,
  TILE_BASE_Z,
  TILE_DEPTH,
  TILE_GLYPH,
} from "./tableMetrics.ts";
import {
  ADDED_KAN_REACH,
  measurePlayerRowWidth,
  PLAYER_ROW_CENTER,
  PLAYER_ROW_MARGIN,
  PLAYER_ROW_WIDTH,
  RIVER_FRAME,
  RIVER_ROWS,
  type HandLine,
  type RowSlot,
} from "./tileLayout.ts";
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
  /**
   * 他家の席ごとの、この画面で列を置ける範囲（席から見た x）。卓の寸法の範囲から、ドラ表示に映る端を削る。削るのは
   * 副露の無い列を真ん中に置く所の手前まで。
   */
  readonly slots: Readonly<Record<OpponentSlot, RowSlot>>;
  /** 手前の手牌の牌面の下の辺と同じ画面の高さに映る卓面の線。自家の副露は、この線の上の卓の右手前の角に置く。 */
  readonly handLine: HandLine;
}

/** ドラ表示（供託・本場を含む）の画面の上の大きさ（卓の左上から、px）。上端は収め方が決める。 */
export interface HudBox {
  readonly left: number;
  readonly width: number;
  readonly height: number;
}

/**
 * 上家と下家の名札の置き場。卓の枠の左と右の外に見えている幅（px）と、名札が列の外の端から要る幅（名前を切った
 * 名札に、列との間と画面の端との間を足した px）。
 */
export interface SideRoom {
  readonly left: number;
  readonly right: number;
  readonly tag: number;
}

/** 牌を入れない画面の矩形（ドラ表示）と、牌の箱との間に少なくとも空ける長さ（px）。 */
type KeepOut = ScreenRect & { readonly margin: number };

/**
 * 列の牌 1 枚の箱。席から見た奥行きの、列の線から外（卓のふちの側）と内（卓の真ん中の側）への長さと高さは牌の幅を
 * 1 とする長さ、lift は牌を持ち上げる高さ（卓の上の長さ）。
 */
interface TileBox {
  readonly outer: number;
  readonly inner: number;
  readonly tall: number;
  readonly lift: number;
}
/** 副露の無い列の牌（立てた手牌とツモ牌）の箱。 */
const STANDING_TILE: TileBox = {
  outer: TILE_DEPTH / 2,
  inner: TILE_DEPTH / 2,
  tall: 4 / 3,
  lift: 0,
};
/** 副露のある列のどの牌も入る箱（表に寝かせた牌の奥行きと加槓の牌の分、立てた牌の高さとツモ牌を持ち上げる高さ）。 */
const ANY_TILE: TileBox = {
  outer: 2 / 3,
  inner: ADDED_KAN_REACH,
  tall: 4 / 3,
  lift: DRAW_LIFT,
};
/** 置き終えた列のどの牌も入る箱（ANY_TILE から、届く途中のツモ牌を持ち上げる高さを除く）。 */
const RESTING_TILE: TileBox = { ...ANY_TILE, lift: 0 };

export interface Composition {
  readonly cameraEnvelope: Readonly<Record<SeatSlot, THREE.Mesh>>;
  readonly handEnvelope: THREE.Mesh;
  readonly rowWidth: number;
  /**
   * 卓と手牌のカメラを画面に収め、各部の位置を返す。画面の大きさ・形・操作バーの高さ・縮尺が前と同じなら、
   * 何もせず前の位置を返す。
   *
   * @param width 卓の幅（px）
   * @param height 卓の高さ（px）
   * @param playbackHeight 操作バーの高さ（px）
   * @param scale 部品と間隔の縮尺
   * @param hud ドラ表示の大きさ。牌はその矩形に入れない
   * @param sides 上家と下家の名札の置き場。横長の形では、列の真ん中の外に名札が入らなければ卓を小さくする
   */
  fit(
    width: number,
    height: number,
    form: ScreenForm,
    playbackHeight: number,
    scale: number,
    hud?: HudBox | null,
    sides?: SideRoom | null,
  ): Anchors;
}

/** 手前の手牌を映すカメラの仰角（度）と、そのカメラが見る点。 */
const HAND_ELEVATION = 40;
const HAND_TARGET = new THREE.Vector3(0.22, 0, 0.72);
/**
 * 手前の手牌を映すカメラの画角（度）。小さい画角で遠くから映すので、どの牌も同じ長方形に映り、牌の頭の厚みも同じだけ
 * 見える。カメラの手前と奥の面は、見る点からの距離の前後 HAND_DEPTH（卓の上の長さ）に置く。
 */
const HAND_FOV = 2;
const HAND_DEPTH = 10;
/**
 * 対面の手牌の牌 1 枚が画面に映る幅の、手前の手牌の牌 1 枚の幅に対する比。手前の牌の大きさは対面の牌からこの比で
 * 決めるので、画面の形や卓のカメラの画角が違っても、手前と奥の牌の大きさの釣り合いは同じに見える。
 */
const OPPOSITE_TO_HAND = 0.42;
/**
 * 横長の画面で、手前の列の両端（左は手牌の始まり、右は対局でいちばん長い列を置く幅の終わり）を、上家と下家の列の
 * 真ん中の線を手前の手牌の上の端の高さまで延ばした所から、手前の牌この枚数ぶん内に置く。手前の牌は、この幅に
 * 収まる大きさまでに抑えるので、手前の手牌が上家と下家の列の続きに並んで見えない。
 */
const SIDE_ROW_CLEARANCE = 0.5;
/**
 * 上家と下家の列の線で手前の牌を抑えるときも残す、手前の牌面の字の幅（px。縮尺は掛けない）。小さい画面では、手前の
 * 列が線の内に収まりきらなくても、字の読める大きさは残す。
 */
const READABLE_FACE = 18;
/** 他家の列の外に空ける卓面の幅（牌を立てたときの奥行き、4/3 × 牌の幅を 1 とする）。 */
const FELT_BEYOND_ROWS = 2;
/** 卓が使える画面の幅の割合。残りの幅に、左右の席の名札を列の真ん中の横に置く。 */
const TABLE_WIDTH_SHARE = 0.93;
/** 卓のカメラを遠ざける 1 回の距離と、遠ざける回数の上限。 */
const DISTANCE_STEP = 0.25;
const DISTANCE_STEPS = 400;
/** 縦長の画面で、手前の手牌の下の端から卓の下の一覧までの間（px）。 */
const REVIEW_GAP = 44;

const radians = (degrees: number) => (degrees * Math.PI) / 180;

/**
 * 卓の中心から左右に x、手前に y 離れた卓面の高さの点が、角の丸い正方形の卓面の中に入る、いちばん小さい卓の拡大率。
 */
function feltExpansion(x: number, y: number): number {
  const half = FELT_SIZE / 2,
    // 卓の中心から、角の丸みの円の中心までの距離。
    inner = half - FELT_CORNER,
    far = Math.max(x, y),
    near = Math.min(x, y),
    straight = far / half;
  // 近いほうの距離が角の丸みに掛からなければ、遠いほうの距離が辺に届く拡大率でよい。
  if (near <= inner * straight) return straight;
  // 点が角の丸みの円の上に来る拡大率 e。(far - inner·e)² + (near - inner·e)² = (FELT_CORNER·e)² を解く。
  const a = 2 * inner ** 2 - FELT_CORNER ** 2,
    b = inner * (far + near);
  return (b - Math.sqrt(b ** 2 - a * (far ** 2 + near ** 2))) / a;
}

export function createComposition(
  tableScene: TableScene,
  rowWidth = PLAYER_ROW_WIDTH,
): Composition {
  const {
    camera,
    handCamera,
    tableFrame,
    feltSurface,
    fabricTex,
    centerGroup,
    riverFrame,
  } = tableScene;
  const { keep } = tableScene.resources;
  const oppositeEdge = new THREE.Vector3(),
    tileFoot = new THREE.Vector3(),
    corner = new THREE.Vector3(),
    keepPoint = new THREE.Vector3();
  let fitted: {
    width: number;
    height: number;
    form: ScreenForm;
    playbackHeight: number;
    scale: number;
    hud: string;
    sides: string;
    anchors: Anchors;
  } | null = null;
  // 各席の河・手牌・加槓牌・ツモ牌を収める箱。カメラはこの箱で合わせる。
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

  /**
   * 自家の河と、他家の手牌の列を収める箱を、牌の並びの大きさに合わせて置く。
   *
   * @param lift 他家の列の箱に足す、届く途中のツモ牌を持ち上げる高さ
   */
  function placeEnvelopes(dimensions: TableDimensions, lift: number) {
    const s = dimensions.opponentScale,
      front = cameraEnvelope.south;
    front.scale.set(
      5 * dimensions.pitchX + dimensions.riverWidth,
      (RIVER_ROWS - 1) * dimensions.pitchY + (4 / 3) * dimensions.riverWidth,
      TILE_DEPTH,
    );
    front.position.set(
      dimensions.riverStart + 2.5 * dimensions.pitchX,
      -dimensions.riverRadius - ((RIVER_ROWS - 1) / 2) * dimensions.pitchY,
      TILE_BASE_Z + TILE_DEPTH / 2,
    );
    (["north", "west", "east"] as const).forEach((seat) => {
      const m = cameraEnvelope[seat],
        slot = dimensions.opponentSlots[seat],
        p = local(
          seat,
          (slot.left + slot.right) / 2,
          -dimensions.opponentRadius,
        ),
        depth = (4 / 3) * s + lift;
      m.scale.set(slot.right - slot.left, (4 / 3) * s, depth);
      m.rotation.z = p.angle;
      m.position.set(p.x, p.y, TILE_BASE_Z + depth / 2);
    });
  }

  /**
   * 画面に写した範囲 b の上端が画面の上から top（px）に来て、左右の真ん中が画面の真ん中から右へ shift（正規化した
   * 画面座標）の所に来るよう、投影をずらす。
   */
  function positionProjection(
    cam: THREE.PerspectiveCamera,
    b: Bounds,
    height: number,
    top: number,
    shift = 0,
  ) {
    cam.projectionMatrix.elements[8] = (b.minX + b.maxX) / 2 - shift;
    cam.projectionMatrix.elements[9] = b.maxY - (1 - (2 * top) / height);
    cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
  }

  function fitComposition(
    width: number,
    height: number,
    form: ScreenForm,
    playbackHeight: number,
    scale: number,
    hud: HudBox | null,
    sides: SideRoom | null,
  ): Anchors {
    const framing = FRAMINGS[form];
    tableFrame.visible = framing.framed;
    const dimensions = tableDimensions(LAYOUT_OF[form]);
    const scaleTable = (expansion: number) => {
      const [feltX, feltY] = framing.felt ?? [expansion, expansion];
      tableFrame.scale.set(expansion, expansion, 1);
      feltSurface.scale.set(feltX, feltY, 1);
    };
    // 他家の列の外の端から、どの辺も牌 FELT_BEYOND_ROWS 枚の奥行き（1 枚が 4/3 × 牌の幅）の卓面を空けて卓のふちを置く。
    // 卓の上の間は 4 辺で同じなので、遠くに映る奥の辺でも、対面の列はふちから離れて見える。カメラは牌の箱で合わせるので、
    // ふちを離しても牌は縮まず、ふちが画面の外に出ることがある。
    const rowEdge =
        dimensions.opponentRadius + (2 / 3) * dimensions.opponentScale,
      tableExpansion =
        (rowEdge + FELT_BEYOND_ROWS * (4 / 3) * dimensions.opponentScale) /
        (FELT_SIZE / 2);
    scaleTable(tableExpansion);
    fabricTex.repeat.set(...framing.weave);
    const centerScale = dimensions.centerWidth / 5.65;
    centerGroup.scale.set(centerScale, centerScale, 1);
    // 河を囲む線は、河の 3 段目の外の端のすぐ外に、2 本を RIVER_FRAME.width だけ離して引く。
    riverFrame.forEach((line, i) => {
      const r = dimensions.riverOuter + RIVER_FRAME.gap + i * RIVER_FRAME.width;
      line.scale.set(r, r, 1);
    });
    placeEnvelopes(dimensions, framing.drawLift ? DRAW_LIFT : 0);

    const elevation = radians(framing.elevation),
      handElevation = radians(HAND_ELEVATION);
    camera.fov = framing.fov(width / scale);
    handCamera.fov = HAND_FOV;
    camera.aspect = handCamera.aspect = width / height;
    // 収め方の表の長さは縮尺が 1 のときの px なので、画面の長さは縮尺で割って渡し、表の長さには縮尺を掛ける。
    const between = framing.gap(width / scale) * scale,
      sideReserve = framing.side * scale,
      availableHandWidth = framing.handWidth(width / scale) * scale,
      top = framing.top * scale,
      // 手前の手牌と操作バーの間。
      barGap = framing.bar.gap * scale,
      // 手前の手牌の下に重ねずに置く操作バーと、その間。
      belowHand = framing.bar.reserved ? barGap + playbackHeight : 0,
      // 対面の手牌の牌 1 枚の、立てた牌の高さの真ん中。
      oppositeZ = TILE_BASE_Z + (2 / 3) * dimensions.opponentScale;
    let distance = 18,
      // 手牌の列の幅が画角に収まる距離から始め、列の幅が求める幅になるまで合わせる。
      handDistance = rowWidth / (2 * Math.tan(radians(HAND_FOV / 2))),
      // 画面の下に空ける高さ。
      bottom = 0,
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
      handCamera.near = Math.max(0.1, handDistance - HAND_DEPTH);
      handCamera.far = handDistance + HAND_DEPTH;
      handCamera.updateMatrixWorld();
      handCamera.updateProjectionMatrix();
      return pointBounds([handEnvelope], handCamera);
    };
    const pixelHeight = (bounds: Bounds) =>
      ((bounds.maxY - bounds.minY) * height) / 2;
    /** ドラ表示の上端。横長の形では画面の上から決まった所、縦の形では卓の上端から決まった高さの所。 */
    const hudTopOf = (tableTop: number) =>
      framing.hudAboveTable === null
        ? framing.hudTop * scale
        : Math.max(
            framing.hudTop * scale,
            tableTop - framing.hudAboveTable * scale,
          );
    /** 牌を入れないドラ表示の矩形（間を足す）。 */
    const keepOut = (hud: HudBox, hudTop: number): KeepOut => ({
      x: hud.left,
      y: hudTop,
      w: hud.width,
      h: hud.height,
      margin: TAG_CLEARANCE * scale,
    });
    /**
     * 卓のカメラの投影をまだずらしていない（範囲 b を画面の左右の真ん中に、卓と手牌の高さの和が total の組の上端を
     * 収め方の決める所に置く前の）ときに、他家の副露の無い列を真ん中に置いたときの両端の牌 1 枚が、ドラ表示に映るか。
     * 手牌の始まる端には立てた手牌だけが来る。反対の端には、副露の列の表に寝かせた牌と加槓の牌も来る（副露 4 つの列は
     * 副露の無い列と同じほどの長さ）。
     */
    const usualRowsUnderHud = (
      dimensions: TableDimensions,
      b: Bounds,
      width: number,
      height: number,
      total: number,
      hud: HudBox,
    ) => {
      const s = dimensions.opponentScale,
        half = (measurePlayerRowWidth([]) * s) / 2,
        center = PLAYER_ROW_CENTER * s,
        tableTop =
          top + Math.max(0, height - top - bottom - total) * framing.spare,
        keep = keepOut(hud, hudTopOf(tableTop));
      const toScreen = (p: THREE.Vector3) => ({
        x: ((p.x - (b.minX + b.maxX) / 2 + 1) * width) / 2,
        y: ((b.maxY - p.y) * height) / 2 + tableTop,
      });
      return (["west", "north", "east"] as const).some(
        (seat) =>
          endCovers(
            dimensions,
            seat,
            center - half,
            center - half + s,
            toScreen,
            keep,
            STANDING_TILE,
          ) ||
          endCovers(
            dimensions,
            seat,
            center + half - s,
            center + half,
            toScreen,
            keep,
            RESTING_TILE,
          ),
      );
    };
    /**
     * 卓のカメラの投影をまだずらしていない（範囲 b を画面の左右の真ん中に置く前の）ときに、上家と下家の副露の無い列の
     * 真ん中の前後の牌の外の端から、卓の枠の外に見えている所の端までに、名札の幅が入らないか。名札とその上の「リーチ」の
     * 文字の高さに入る真ん中の前後 3 枚を、名札の置き方と同じく、副露の表に寝かせた牌も入る箱で見る。
     */
    const sideTagsCut = (b: Bounds, room: SideRoom) => {
      const s = dimensions.opponentScale,
        R = dimensions.opponentRadius,
        center = PLAYER_ROW_CENTER * s;
      const screenXs = (seat: "west" | "east") => {
        const xs: number[] = [];
        for (const x of [center - 1.5 * s, center + 1.5 * s])
          for (const y of [
            -R - RESTING_TILE.outer * s,
            -R + RESTING_TILE.inner * s,
          ])
            for (const z of [
              TILE_BASE_Z,
              TILE_BASE_Z + RESTING_TILE.tall * s,
            ]) {
              const q = local(seat, x, y),
                p = keepPoint.set(q.x, q.y, z).project(camera);
              xs.push(((p.x - (b.minX + b.maxX) / 2 + 1) * width) / 2);
            }
        return xs;
      };
      return (
        Math.min(...screenXs("west")) + room.left < room.tag ||
        width + room.right - Math.max(...screenXs("east")) < room.tag
      );
    };
    /**
     * 卓のカメラの投影をまだずらしていない（範囲 b を画面の左右の真ん中に置く前の）ときに、手前の列の両端が、上家と
     * 下家の列の真ん中の線を手前の手牌の上の端の高さまで延ばした所から SIDE_ROW_CLEARANCE 枚ぶん内に入る、手前の列の
     * いちばん広い幅（px）。手前の列は画面の左右の真ん中に置き、両端は列を置く幅の端から余白の半分だけ内にある。
     */
    const sideRowsRoom = (b: Bounds) => {
      const R = dimensions.opponentRadius,
        handTop = pixelHeight(b) + between,
        // 列を置く幅の半分（牌の幅が 1）のうち、列の端から線までに要る長さ。
        reach = rowWidth / 2 - PLAYER_ROW_MARGIN / 2 + SIDE_ROW_CLEARANCE;
      // 列の真ん中の線の上の点（席から見た x）の、画面の左右の真ん中からの x と、卓の上の端からの y（px）。
      const onLine = (seat: "west" | "east", x: number) => {
        const q = local(seat, x, -R),
          p = keepPoint.set(q.x, q.y, TILE_BASE_Z).project(camera);
        return {
          x: ((p.x - (b.minX + b.maxX) / 2) * width) / 2,
          y: ((b.maxY - p.y) * height) / 2,
        };
      };
      const lineAt = (seat: "west" | "east") => {
        const slot = dimensions.opponentSlots[seat],
          a = onLine(seat, slot.left),
          c = onLine(seat, slot.right);
        return a.x + ((c.x - a.x) * (handTop - a.y)) / (c.y - a.y);
      };
      return (Math.min(-lineAt("west"), lineAt("east")) * rowWidth) / reach;
    };
    // 卓と手牌のカメラを一緒に合わせて収める。手前の牌の大きさは対面の牌から決め、画面が大きいだけでは大きくしない。
    // 横長の形では、手前の列が上家と下家の列の線から内に収まる大きさまでに抑える（字の読める大きさは残す）。
    for (let i = 0; i < DISTANCE_STEPS; i++) {
      b = setTable();
      const oppositeLeft = oppositeEdge
        .set(
          -dimensions.opponentScale / 2,
          dimensions.opponentRadius,
          oppositeZ,
        )
        .project(camera).x;
      const oppositeRight = oppositeEdge
        .set(dimensions.opponentScale / 2, dimensions.opponentRadius, oppositeZ)
        .project(camera).x;
      const oppositePixels = ((oppositeRight - oppositeLeft) * width) / 2;
      const handPixels = Math.min(
        availableHandWidth,
        rowWidth *
          Math.max(framing.handMinimum, oppositePixels / OPPOSITE_TO_HAND),
        LAYOUT_OF[form] === "desktop"
          ? Math.max(
              sideRowsRoom(b),
              (rowWidth * READABLE_FACE) / TILE_GLYPH.width,
            )
          : Infinity,
      );
      const handWidth = (handPixels * 2) / width;
      hb = setHand();
      // 手牌の幅が求める幅の 1/10000 まで近づけば止める。画面の幅によらない割合で止めるので、枠の大きさだけが違う画面は
      // 同じ絵になる。
      for (let adjustment = 0; adjustment < 6; adjustment++) {
        const projectedWidth = hb.maxX - hb.minX;
        if (Math.abs(projectedWidth / handWidth - 1) < 1e-4) break;
        handDistance *= projectedWidth / handWidth;
        hb = setHand();
      }
      // 手前の牌の下に underHand を残す。牌の下の端（立てた手牌の牌を囲む箱の手前の下の辺で、牌面の下の辺の真下の卓面。
      // 卓の角に置く自家の副露は、牌面の下の辺までに映る）から手牌を囲む箱の下の端までの余白で足りない分を、画面の下に
      // 空ける。
      const tileBottom = tileFoot
        .set(PLAYER_ROW_CENTER, -HAND_TILE_REACH, TILE_BASE_Z)
        .project(handCamera).y;
      bottom = Math.max(
        framing.bottom * scale,
        framing.underHand * scale - ((tileBottom - hb.minY) * height) / 2,
      );
      const total = pixelHeight(b) + between + pixelHeight(hb) + belowHand;
      if (
        ((b.maxX - b.minX) * width) / 2 <=
          Math.min(width * TABLE_WIDTH_SHARE, width - 2 * sideReserve) &&
        total <= height - top - bottom &&
        // 副露の無い列を真ん中に置いたときの端がドラ表示に映るなら、卓を小さくする。列を寄せた分は後で範囲を削る。
        // ドラ表示を卓の上の端から決まった高さに置く形では、卓を小さくしてもドラ表示は卓と一緒に動くので、縮めない。
        !(
          hud &&
          framing.hudAboveTable === null &&
          usualRowsUnderHud(dimensions, b, width, height, total, hud)
        ) &&
        // 横長の形では、上家と下家の列の真ん中の外に名札が入らなければ、卓を小さくする。
        !(sides && LAYOUT_OF[form] === "desktop" && sideTagsCut(b, sides))
      )
        break;
      distance += DISTANCE_STEP;
    }
    const tableHeight = pixelHeight(b),
      handHeight = pixelHeight(hb),
      total = tableHeight + between + handHeight + belowHand;
    const spare = Math.max(0, height - top - bottom - total);
    const tableTop = top + spare * framing.spare;
    positionProjection(camera, b, height, tableTop);
    if (framing.fill) {
      // 画面の下の左右の角が卓面の高さのどこに当たるかを求め、その点が卓面の中に入るまで、正方形の卓を広げる。
      // 卓の手前の辺は、画面の下の辺か、その外に来る。
      let reach = 0,
        depth = 0;
      for (const x of [-1, 1]) {
        const ray = corner
          .set(x, -1, 0.5)
          .unproject(camera)
          .sub(camera.position);
        reach = Math.max(
          reach,
          Math.abs(camera.position.x - (ray.x * camera.position.z) / ray.z),
        );
        depth = Math.max(
          depth,
          (ray.y * camera.position.z) / ray.z - camera.position.y,
        );
      }
      scaleTable(Math.max(tableExpansion, feltExpansion(reach, depth)));
    }
    const handTop = tableTop + tableHeight + between,
      hudTop = hudTopOf(tableTop);
    // 列の左の端が handInset より外に出るときは、その分だけ列を右へずらす。
    const handShift = Math.max(
      0,
      framing.handInset * scale -
        (width - ((hb.maxX - hb.minX) * width) / 2) / 2,
    );
    positionProjection(
      handCamera,
      hb,
      height,
      handTop,
      (2 * handShift) / width,
    );
    return {
      handLine: handLineOf(),
      handTop,
      playbackTop:
        framing.bar.below === "hand"
          ? handTop + handHeight + barGap
          : tableTop + tableHeight + barGap,
      reviewTop: tableTop + total + REVIEW_GAP,
      hudTop,
      slots: hud
        ? clipSlots(dimensions, width, height, keepOut(hud, hudTop))
        : dimensions.opponentSlots,
    };
  }

  /**
   * 卓と手牌のカメラを合わせた後の、手前の手牌の牌面の下の辺と同じ画面の高さに映る卓面（牌の底の高さ）の線。卓のカメラは
   * 左右に傾けないので、画面の横の線は卓面の x の向きの線に映る。線の上の x と手牌の列の x は、どちらも画面の x に 1 次で
   * 映るので、その対応を倍率と足す数で返す。
   */
  function handLineOf(): HandLine {
    const footZ = TILE_BASE_Z + HAND_FACE_LIFT,
      foot = tileFoot
        .set(PLAYER_ROW_CENTER, -HAND_TILE_REACH, footZ)
        .project(handCamera);
    const ray = corner
      .set(0, foot.y, 0.5)
      .unproject(camera)
      .sub(camera.position);
    const line =
      camera.position.y + (ray.y * (TILE_BASE_Z - camera.position.z)) / ray.z;
    const onTable = (x: number) =>
        keepPoint.set(x, line, TILE_BASE_Z).project(camera).x,
      onRow = (x: number) =>
        keepPoint.set(x, -HAND_TILE_REACH, footZ).project(handCamera).x;
    const table0 = onTable(0),
      row0 = onRow(0),
      rowUnit = onRow(1) - row0;
    return {
      line,
      rowScale: (onTable(1) - table0) / rowUnit,
      rowOffset: (table0 - row0) / rowUnit,
    };
  }

  /**
   * 列の席から見た x が from から to までの牌 1 枚の箱 tile が、画面で矩形 keep（間 margin を足す）に映るか。toScreen
   * は、卓のカメラで写した点を画面の px に直す。
   */
  function endCovers(
    dimensions: TableDimensions,
    seat: OpponentSlot,
    from: number,
    to: number,
    toScreen: (p: THREE.Vector3) => { x: number; y: number },
    keep: KeepOut,
    tile: TileBox,
  ): boolean {
    const s = dimensions.opponentScale,
      R = dimensions.opponentRadius;
    function* corners() {
      for (const x of [from, to])
        for (const y of [-R - tile.outer * s, -R + tile.inner * s])
          for (const z of [
            TILE_BASE_Z,
            TILE_BASE_Z + tile.tall * s + tile.lift,
          ]) {
            const q = local(seat, x, y);
            yield toScreen(keepPoint.set(q.x, q.y, z).project(camera));
          }
    }
    const { left, top, right, bottom } = screenExtent(corners());
    return (
      left < keep.x + keep.w + keep.margin &&
      right > keep.x - keep.margin &&
      top < keep.y + keep.h + keep.margin &&
      bottom > keep.y - keep.margin
    );
  }

  /**
   * 卓の寸法の範囲から、画面で矩形 keep（間 margin を足す）に映る端を削る。端から牌の幅の 1/4 ずつ内へ削り、端の
   * 牌 1 枚の箱（表に寝かせた牌の幅と加槓の牌の分、立てた牌とツモ牌を持ち上げる高さ）が矩形から離れるまで続ける。
   * 削るのは、副露の無い列を真ん中に置く所の手前まで。
   */
  function clipSlots(
    dimensions: TableDimensions,
    width: number,
    height: number,
    keep: KeepOut,
  ): Record<OpponentSlot, RowSlot> {
    const s = dimensions.opponentScale,
      half = (measurePlayerRowWidth([]) * s) / 2,
      usualLeft = PLAYER_ROW_CENTER * s - half,
      usualRight = PLAYER_ROW_CENTER * s + half,
      step = s / 4;
    const toScreen = (p: THREE.Vector3) => ({
      x: ((p.x + 1) * width) / 2,
      y: ((1 - p.y) * height) / 2,
    });
    const covers = (seat: OpponentSlot, from: number, to: number) =>
      endCovers(dimensions, seat, from, to, toScreen, keep, ANY_TILE);
    const clipped = { ...dimensions.opponentSlots };
    for (const seat of ["west", "north", "east"] as const) {
      let { left, right } = dimensions.opponentSlots[seat];
      while (left + step <= usualLeft && covers(seat, left, left + s))
        left += step;
      while (right - step >= usualRight && covers(seat, right - s, right))
        right -= step;
      clipped[seat] = { left, right };
    }
    return clipped;
  }

  return {
    cameraEnvelope,
    handEnvelope,
    rowWidth,
    fit(width, height, form, playbackHeight, scale, hud = null, sides = null) {
      const hudKey = hud ? `${hud.left},${hud.width},${hud.height}` : "",
        sidesKey = sides ? `${sides.left},${sides.right},${sides.tag}` : "";
      if (
        fitted?.width !== width ||
        fitted.height !== height ||
        fitted.form !== form ||
        fitted.playbackHeight !== playbackHeight ||
        fitted.scale !== scale ||
        fitted.hud !== hudKey ||
        fitted.sides !== sidesKey
      )
        fitted = {
          width,
          height,
          form,
          playbackHeight,
          scale,
          hud: hudKey,
          sides: sidesKey,
          anchors: fitComposition(
            width,
            height,
            form,
            playbackHeight,
            scale,
            hud,
            sides,
          ),
        };
      return fitted.anchors;
    },
  };
}
