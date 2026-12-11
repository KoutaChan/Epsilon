import type { PlayerState } from "@epsilon-reviewer/protocol/result";
import * as THREE from "three";
import { BACK, meldFace } from "../../../../components/tileAssets.ts";
import { displaySeats, SEAT_SLOTS, seatAt } from "../../model/seats.ts";
import { LAYOUT_OF, type Layout } from "../../screen/screenForm.ts";
import { FRAMINGS } from "./framing.ts";
import {
  local,
  tableDimensions,
  type OpponentSlot,
  type TableDimensions,
} from "./projection.ts";
import type { TableScene } from "./scene.ts";
import {
  CENTER_CANVAS_SIZE,
  CENTER_DISPLAY_SIZE,
  CENTER_DISPLAY_Z,
  DRAW_LIFT,
  HAND_TILE_TILT,
  RIICHI_STICK,
  TILE_BASE_Z,
  TILE_DEPTH,
  TILE_GLYPH,
} from "./tableMetrics.ts";
import type { TileTextures } from "./textures.ts";
import {
  concealedTileX,
  nukiTilePosition,
  opponentRowSlot,
  ownHandLeft,
  placeOpponentRow,
  placeOwnMelds,
  PLAYER_ROW_WIDTH,
  riverSlot,
  type HandLine,
  type MeldPlacement,
  type RowSlot,
} from "./tileLayout.ts";
import type { SeatSlot, TableFrame } from "./types.ts";

/** 牌 1 枚の Group に付ける userData。 */
export interface TileData {
  readonly seat: SeatSlot;
  readonly foreground: boolean;
  readonly kind: "hand" | "river" | "meld" | "nuki";
  readonly baseY: number;
  readonly baseZ: number;
}

/** リーチ棒の Group に付ける userData。stick は、その棒を出した席。 */
export interface StickData {
  readonly stick: SeatSlot;
}

/** 河の牌 1 枚。`seat` は絶対の席、`index` は河の中の位置（0 から数え、鳴かれた牌も数える）。 */
export interface RiverPiece {
  readonly group: THREE.Group;
  readonly seat: number;
  readonly index: number;
}
/** 見ている席の手牌 1 枚。`index` は表示の並びでの位置（0 から数える）で、ツモ牌は手牌の枚数（`hand.length`）になる。 */
export interface HandPiece {
  readonly group: THREE.Group;
  readonly index: number;
}

export interface TileFrame {
  /** この更新で作り直した席があるか。 */
  readonly rebuilt: boolean;
  /** 作り直した席に今届いたツモ牌。無ければ null。 */
  readonly arrival: THREE.Group | null;
  readonly river: readonly RiverPiece[];
  readonly hand: readonly HandPiece[];
}

interface TileOptions {
  value: string;
  x?: number;
  y?: number;
  z?: number;
  angle?: number;
  standing?: boolean;
  river?: boolean;
  tsumogiri?: boolean;
  seat?: SeatSlot;
  foreground?: boolean;
  kind: TileData["kind"];
}

/**
 * 1 席ぶんの描画のオブジェクト。席の状態（`player`）が同じオブジェクトのままで、描き方と列の範囲も変わらなければ
 * 作り直さない。
 */
interface SeatTiles {
  readonly player: PlayerState;
  /** 最後の打牌の印を付けたか。 */
  readonly marked: boolean;
  /** 他家の列を置いた範囲。自家の列は null。 */
  readonly slot: RowSlot | null;
  /** 自家の副露を置いた、手牌の牌面の下の辺の線。他家の列は null。 */
  readonly handLine: HandLine | null;
  readonly objects: readonly THREE.Object3D[];
  readonly arrival: THREE.Group | null;
  readonly river: readonly RiverPiece[];
  readonly hand: readonly HandPiece[];
}

const tileData = (group: THREE.Object3D) => group.userData as TileData;

// 中央の表示を描く canvas の 1 px の、中央の表示の座標での長さ。
const DISPLAY_PIXEL = CENTER_DISPLAY_SIZE / CENTER_CANVAS_SIZE;

// ツモ牌が届く途中の位置。自家の牌は操作バーの側へ持ち上げずに手前から入れ、他家の牌は卓の上で持ち上げてから置く。
export function positionDrawArrival(group: THREE.Object3D, remaining: number) {
  const { foreground, baseY, baseZ } = tileData(group);
  const offset = remaining ** 2 * DRAW_LIFT;
  group.position.y = baseY - (foreground ? offset : 0);
  group.position.z = baseZ + (foreground ? 0 : offset);
}

/**
 * 卓の右手前の角に置いた自家の副露の、接地の影が牌の手前の辺から手前へ出る長さと、左右へ出る長さ（牌の幅が 1）。
 */
const OWN_MELD_SHADOW = { front: 0.2, side: 0.06 } as const;

// 手牌は解析結果の時点で理牌してある。局面の配列はそのまま使い、コピーも並べ替えもしない。
export function createTileLayer(
  scene: TableScene,
  textures: Pick<TileTextures, "get">,
  rowWidth = PLAYER_ROW_WIDTH,
) {
  const { pieces, handGroup, centerGroup, materials, tsumogiriBody } = scene;
  const { keep, mesh } = scene.resources;
  const glyphGeometry = keep(
    new THREE.PlaneGeometry(TILE_GLYPH.width, TILE_GLYPH.height),
  );
  const ringGeometry = keep(new THREE.RingGeometry(0.69, 0.72, 40));
  const ringMaterial = keep(
    new THREE.MeshBasicMaterial({
      color: 0xa7e8f9,
      transparent: true,
      opacity: 0.75,
      depthWrite: false,
    }),
  );
  const discardGeometry = keep(new THREE.PlaneGeometry(1.07, 1.4));
  const discardMaterial = keep(
    new THREE.MeshBasicMaterial({
      color: 0xffd67a,
      transparent: true,
      opacity: 0.6,
    }),
  );
  const stickDotGeometry = keep(
    new THREE.CircleGeometry((RIICHI_STICK.dot / 2) * DISPLAY_PIXEL, 32),
  );
  const stickDotMaterial = keep(
    new THREE.MeshBasicMaterial({ color: 0xd8342c }),
  );
  const contactCanvas = document.createElement("canvas");
  contactCanvas.width = 128;
  contactCanvas.height = 160;
  const context = contactCanvas.getContext("2d")!;
  context.filter = "blur(5px)";
  context.fillStyle = "#0009";
  context.beginPath();
  context.roundRect(12, 12, 104, 136, 10);
  context.fill();
  const contactTexture = keep(new THREE.CanvasTexture(contactCanvas));
  const contactGeometry = keep(new THREE.PlaneGeometry(1.14, 1.48));
  const contactMaterial = keep(
    new THREE.MeshBasicMaterial({
      map: contactTexture,
      transparent: true,
      opacity: 0.38,
      depthWrite: false,
      toneMapped: false,
    }),
  );
  const groundMaterial = keep(
    new THREE.MeshBasicMaterial({
      map: contactTexture,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      toneMapped: false,
    }),
  );
  /** 席ごとの描画のオブジェクト。見ている席から数えた順。 */
  const seats: (SeatTiles | null)[] = [null, null, null, null];
  let drawn: { viewSeat: number; reveal: boolean; layout: Layout } | null =
    null;

  function tile(
    {
      value,
      x = 0,
      y = 0,
      z = TILE_BASE_Z,
      angle = 0,
      standing = false,
      river = false,
      tsumogiri = false,
      seat = "south",
      foreground = false,
      kind,
    }: TileOptions,
    objects: THREE.Object3D[],
  ) {
    const back = value === BACK;
    const group = new THREE.Group(),
      body = new THREE.Group();
    const depth = TILE_DEPTH,
      split = back ? 0.43 : 0.17;
    group.add(body);
    mesh(
      1,
      4 / 3,
      split,
      0.065,
      0.02,
      tsumogiri ? tsumogiriBody[1]! : back ? materials.ivory : materials.back,
      0,
      0,
      0,
      body,
    );
    mesh(
      1,
      4 / 3,
      depth - split,
      0.065,
      0.028,
      tsumogiri ? tsumogiriBody : back ? materials.back : materials.ivory,
      0,
      0,
      split - 0.008,
      body,
    );
    if (!back) {
      const glyph = new THREE.Mesh(glyphGeometry, textures.get(value));
      glyph.position.z = depth - 0.004;
      body.add(glyph);
    }
    if (standing) {
      // 自家の牌は立てたまま牌面をカメラへ向け、副露を見下ろすカメラの角度と合わせる。
      const angle = foreground ? (HAND_TILE_TILT * Math.PI) / 180 : Math.PI / 2;
      body.rotation.x = back ? -angle : angle;
      body.position.set(
        0,
        (back ? -1 : 1) * (depth / 2) * Math.sin(angle),
        (2 / 3) * Math.sin(angle),
      );
    }
    group.rotation.z = angle;
    group.position.set(x, y, z);
    group.userData = {
      seat,
      foreground,
      kind,
      baseY: y,
      baseZ: z,
    } satisfies TileData;
    (foreground ? handGroup : pieces).add(group);
    objects.push(group);
    return group;
  }

  function place(
    parent: THREE.Object3D,
    object: THREE.Object3D,
    objects: THREE.Object3D[],
  ) {
    parent.add(object);
    objects.push(object);
  }

  /**
   * 立直した席のリーチ棒。牌と同じ白の、角を少し丸めた細長い棒の真ん中に赤い丸の点を 1 つ付け、中央の表示の
   * 面の、その席の置き場の溝に、表示の辺と平行に置く。中央の表示の子にするので、表示と同じ縮尺になる。
   *
   * @param elevation 卓を映すカメラの仰角（度）
   */
  function riichiStick(
    seat: SeatSlot,
    objects: THREE.Object3D[],
    elevation: number,
  ) {
    const position = local(
      seat,
      (RIICHI_STICK.x + RIICHI_STICK.width / 2) * DISPLAY_PIXEL,
      -(RIICHI_STICK.y + RIICHI_STICK.height / 2) * DISPLAY_PIXEL,
    );
    const group = new THREE.Group();
    mesh(
      RIICHI_STICK.width * DISPLAY_PIXEL,
      RIICHI_STICK.height * DISPLAY_PIXEL,
      RIICHI_STICK.thickness,
      RIICHI_STICK.corner * DISPLAY_PIXEL,
      RIICHI_STICK.thickness / 3,
      materials.ivory,
      0,
      0,
      0,
      group,
    );
    const dot = new THREE.Mesh(stickDotGeometry, stickDotMaterial);
    dot.position.z = RIICHI_STICK.thickness + 0.002;
    group.add(dot);
    group.rotation.z = position.angle;
    // 棒の上の面は、厚みの分だけカメラから遠い側へずれて見える。そのずれの半分だけ棒をカメラの側に置き、見える棒の
    // 真ん中を、置く所の真ん中に合わせる。中央の表示は高さを拡大しないので、ずれを表示の倍率で割って表示の座標に直す。
    const nearer =
      RIICHI_STICK.thickness /
      Math.tan((elevation * Math.PI) / 180) /
      2 /
      centerGroup.scale.y;
    group.position.set(position.x, position.y - nearer, CENTER_DISPLAY_Z);
    group.userData = { stick: seat } satisfies StickData;
    place(centerGroup, group, objects);
  }

  /** 他家のツモ牌の下の卓面に輪を置く。 */
  function drawRing(group: THREE.Group, objects: THREE.Object3D[]) {
    const ring = new THREE.Mesh(ringGeometry, ringMaterial);
    ring.scale.set(group.scale.x, group.scale.y * 1.15, 1);
    ring.position.set(group.position.x, group.position.y, 0.09);
    place(pieces, ring, objects);
  }

  function buildSeat(
    relativeSeat: number,
    player: PlayerState,
    seatIndex: number,
    marked: boolean,
    frame: TableFrame,
    dimensions: TableDimensions,
    slot: RowSlot | null,
    handLine: HandLine,
  ): SeatTiles {
    const { event, reveal, animateDraw } = frame;
    const seat = SEAT_SLOTS[relativeSeat]!,
      foreground = relativeSeat === 0;
    const objects: THREE.Object3D[] = [];
    const river: RiverPiece[] = [];
    const hand: HandPiece[] = [];
    let arrival: THREE.Group | null = null;
    // 自家の手牌は手牌のカメラで、対局でいちばん長い列を置く幅の左の端から並べる。他家の列は卓の上の席の範囲に置く。
    const placed = slot
      ? placeOpponentRow(player.melds, slot, dimensions.opponentScale)
      : null;
    const handLeft = placed ? placed.row.handLeft : ownHandLeft(rowWidth),
      scale = placed ? placed.scale : 1;
    const count = player.hand.length + (player.draw ? 1 : 0);
    for (let i = 0; i < count; i++) {
      const drawnTile = i === player.hand.length;
      const concealed = !foreground && !reveal;
      const x = concealedTileX(i, drawnTile, handLeft);
      const group = tile(
        {
          value: concealed ? BACK : drawnTile ? player.draw! : player.hand[i]!,
          ...(placed
            ? local(seat, placed.x(x), -dimensions.opponentRadius)
            : { x, y: 0 }),
          seat,
          foreground,
          standing: foreground || concealed,
          kind: "hand",
        },
        objects,
      );
      group.scale.setScalar(scale);
      if (foreground) hand.push({ group, index: i });
      if (drawnTile) {
        if (!foreground) drawRing(group, objects);
        if (
          animateDraw &&
          event.eventType === "tsumo" &&
          event.actor === seatIndex
        )
          arrival = group;
      }
    }

    let drawnIndex = 0,
      sidewaysOffset = 0,
      pendingRiichiMarker = false;
    for (const [riverIndex, discarded] of player.river.entries()) {
      // 立直の宣言牌が鳴かれたときは、次に河に残る牌を横に曲げる。
      pendingRiichiMarker ||= discarded.riichi === true;
      if (discarded.called) continue;
      const sideways = pendingRiichiMarker;
      pendingRiichiMarker = false;
      // 横向きの牌が伸ばした分は、段の始まりでだけ戻す。3 段目は 13 枚目から後を全部並べる。
      const { row, column } = riverSlot(drawnIndex++);
      if (column === 0) sidewaysOffset = 0;
      const extra = sideways ? dimensions.riverWidth / 3 : 0;
      const position = local(
        seat,
        dimensions.riverStart +
          column * dimensions.pitchX +
          sidewaysOffset +
          extra / 2,
        -dimensions.riverRadius - row * dimensions.pitchY,
      );
      sidewaysOffset += extra;
      const group = tile(
        {
          value: discarded.tile,
          ...position,
          angle: position.angle + (sideways ? Math.PI / 2 : 0),
          river: true,
          kind: "river",
          tsumogiri: discarded.tsumogiri === true,
          seat,
        },
        objects,
      );
      group.scale.set(dimensions.riverWidth, dimensions.riverWidth, 1);
      // もしもの当たり判定は、絶対の席と河の中の位置（鳴かれた牌も数える）で牌を指す。
      river.push({ group, seat: seatIndex, index: riverIndex });
      if (marked && discarded === player.river.at(-1)) {
        const marker = new THREE.Mesh(discardGeometry, discardMaterial);
        marker.position.set(group.position.x, group.position.y, 0.08);
        marker.rotation.z = group.rotation.z;
        marker.scale.set(dimensions.riverWidth, dimensions.riverWidth, 1);
        place(pieces, marker, objects);
      }
    }

    if (player.riichi)
      riichiStick(seat, objects, FRAMINGS[frame.form].elevation);

    // 抜いた北は副露・手牌の列に入れず、自家も他家も卓の上に、河の牌と同じ大きさで並べる。
    for (let index = 0; index < player.nuki; index++) {
      const { x, y } = nukiTilePosition(index, drawnIndex, dimensions);
      const position = local(seat, x, y);
      const group = tile(
        { value: "N", ...position, river: true, kind: "nuki", seat },
        objects,
      );
      group.scale.set(dimensions.riverWidth, dimensions.riverWidth, 1);
    }

    // 他家の副露は手牌と同じ列・縮尺で、自家の副露は手牌の列から外して卓の右手前の角に、どちらも卓のカメラで描く。
    if (placed)
      for (const placement of placed.row.melds)
        meldTile(
          placement,
          seat,
          placed.x(placement.x),
          -dimensions.opponentRadius + placement.y * scale,
          scale,
          objects,
        );
    else {
      const own = placeOwnMelds(player.melds, dimensions, handLine, rowWidth);
      groundShadows(own.melds, own.scale, objects);
      for (const placement of own.melds)
        meldTile(placement, seat, placement.x, placement.y, own.scale, objects);
    }
    return {
      player,
      marked,
      slot,
      handLine: placed ? null : handLine,
      objects,
      arrival,
      river,
      hand,
    };
  }

  /** 副露の牌 1 枚を、席 seat から見た卓の上の所 x・y に牌の幅 scale で置き、牌の下に接地の影を敷く。 */
  function meldTile(
    { meld, index, sideways }: MeldPlacement,
    seat: SeatSlot,
    x: number,
    y: number,
    scale: number,
    objects: THREE.Object3D[],
  ) {
    const position = local(seat, x, y);
    const group = tile(
      {
        value: meldFace(meld, index),
        ...position,
        angle: position.angle + (sideways ? Math.PI / 2 : 0),
        seat,
        kind: "meld",
      },
      objects,
    );
    group.scale.setScalar(scale);
    const contact = new THREE.Mesh(contactGeometry, contactMaterial);
    contact.rotation.z = group.rotation.z;
    contact.position.set(position.x, position.y - 0.035, 0.075);
    contact.scale.set(scale, scale, 1);
    place(pieces, contact, objects);
  }

  /**
   * 卓の右手前の角に置いた自家の副露ごとに、暗い卓面でも置いた牌に見えるよう、牌の下から手前へ少し出る接地の影を敷く。
   * 加槓で足した牌は鳴いた牌の奥へ出るので、副露の影に含めず（含めると、縦の牌の奥の卓面まで影が広がる）、その牌だけの
   * 影を敷く。
   */
  function groundShadows(
    melds: readonly MeldPlacement[],
    scale: number,
    objects: THREE.Object3D[],
  ) {
    const extents = new Map<
      object,
      { left: number; right: number; front: number; back: number }
    >();
    for (const placement of melds) {
      const { meld, x, y, added, sideways } = placement;
      const key = added ? placement : meld,
        halfWidth = (sideways ? 2 / 3 : 1 / 2) * scale,
        halfDepth = (sideways ? 1 / 2 : 2 / 3) * scale,
        extent = extents.get(key);
      extents.set(key, {
        left: Math.min(extent?.left ?? Infinity, x - halfWidth),
        right: Math.max(extent?.right ?? -Infinity, x + halfWidth),
        front: Math.min(extent?.front ?? Infinity, y - halfDepth),
        back: Math.max(extent?.back ?? -Infinity, y + halfDepth),
      });
    }
    // 影の画像は牌の形を 1.14 × 1.48 の板にぼかしたものなので、副露の形に合わせて引き伸ばす。
    for (const { left, right, front, back } of extents.values()) {
      const shadow = new THREE.Mesh(contactGeometry, groundMaterial);
      shadow.scale.set(
        (right - left + 2 * OWN_MELD_SHADOW.side * scale) / 1.14,
        (back - front + OWN_MELD_SHADOW.front * scale) / 1.48,
        1,
      );
      shadow.position.set(
        (left + right) / 2,
        (front - OWN_MELD_SHADOW.front * scale + back) / 2,
        0.075,
      );
      place(pieces, shadow, objects);
    }
  }

  function remove(entry: SeatTiles) {
    for (const object of entry.objects) object.removeFromParent();
  }

  /**
   * 局面を描く。作り直すのは、席の状態のオブジェクトか最後の打牌の印か列の範囲が変わった席だけ。視点・全員の手牌を
   * 見せるか・配置のどれかが変わったときは、全ての席を作り直す。
   *
   * @param slots 画面に合わせた他家の席ごとの範囲（収め方が決める）
   * @param handLine 手牌の牌面の下の辺の線（収め方が決める）。線が変われば自家の席を作り直す
   */
  function update(
    frame: TableFrame,
    slots: Readonly<Record<OpponentSlot, RowSlot>>,
    handLine: HandLine,
  ): TileFrame {
    const { snapshot, event, viewSeat, reveal } = frame;
    const layout = LAYOUT_OF[frame.form];
    const all =
      drawn === null ||
      drawn.viewSeat !== viewSeat ||
      drawn.reveal !== reveal ||
      drawn.layout !== layout;
    drawn = { viewSeat, reveal, layout };
    const dimensions = tableDimensions(layout);
    let rebuilt = false;
    let arrival: THREE.Group | null = null;
    const seatCount = snapshot.players.length;
    const positions = displaySeats(seatCount);
    const eastMelds =
      snapshot.players[seatAt(viewSeat, positions[1]!, seatCount)]!.melds;
    for (const [relativeSeat, offset] of positions.entries()) {
      if (offset === null) {
        if (seats[relativeSeat]) remove(seats[relativeSeat]!);
        seats[relativeSeat] = null;
        continue;
      }
      const seatIndex = seatAt(viewSeat, offset, seatCount);
      const player = snapshot.players[seatIndex]!;
      const marked = event.eventType === "dahai" && event.actor === seatIndex;
      const seat = SEAT_SLOTS[relativeSeat]!,
        slot =
          seat === "south"
            ? null
            : opponentRowSlot(seat, slots, dimensions, eastMelds),
        line = seat === "south" ? handLine : null;
      const current = seats[relativeSeat];
      if (
        !all &&
        current &&
        current.player === player &&
        current.marked === marked &&
        current.slot?.left === slot?.left &&
        current.slot?.right === slot?.right &&
        current.handLine?.line === line?.line &&
        current.handLine?.rowScale === line?.rowScale &&
        current.handLine?.rowOffset === line?.rowOffset
      )
        continue;
      if (current) remove(current);
      const next = buildSeat(
        relativeSeat,
        player,
        seatIndex,
        marked,
        frame,
        dimensions,
        slot,
        handLine,
      );
      seats[relativeSeat] = next;
      rebuilt = true;
      arrival ??= next.arrival;
    }
    const built = seats.filter((entry) => entry !== null);
    return {
      rebuilt,
      arrival,
      river: built.flatMap((entry) => entry.river),
      hand: built[0]!.hand,
    };
  }

  return { update };
}
