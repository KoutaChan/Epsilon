import {
  CENTER_CANVAS_SIZE,
  CENTER_DISPLAY_SIZE,
  CENTER_DISPLAY_Z,
  FELT_CORNER,
  FELT_SIZE,
  RIICHI_SLOT,
  SCORE_BOX,
  WIND_BOX,
} from "./tableMetrics.ts";
import * as THREE from "three";
import { createResources, type Resources } from "./resources.ts";
import type { TableFrame } from "./types.ts";
import { displaySeats, seatAt, seatOffset } from "../../model/seats.ts";

export interface TableMaterials {
  readonly ivory: THREE.MeshPhysicalMaterial;
  readonly back: THREE.MeshPhysicalMaterial;
  readonly rail: THREE.MeshPhysicalMaterial;
  readonly trim: THREE.MeshStandardMaterial;
  readonly case: THREE.MeshStandardMaterial;
  readonly black: THREE.MeshPhysicalMaterial;
}

export interface TableScene {
  readonly resources: Resources;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly table: THREE.Group;
  /** 卓の上の牌（他家の手牌の列と、全員の河）。 */
  readonly pieces: THREE.Group;
  readonly handScene: THREE.Scene;
  readonly handCamera: THREE.PerspectiveCamera;
  /** 見ている席の手牌と副露。 */
  readonly handGroup: THREE.Group;
  readonly materials: TableMaterials;
  /** ツモ切りの牌に使う、牌面と側面のマテリアル。 */
  readonly tsumogiriBody: THREE.Material[];
  /** 卓の枠。 */
  readonly tableFrame: THREE.Group;
  readonly feltSurface: THREE.Mesh;
  readonly fabricTex: THREE.CanvasTexture;
  readonly centerGroup: THREE.Group;
  /** 卓面の河を囲む 2 本の細い線（内側・外側）。半径 1 の四角で描き、河の大きさに合わせて広げる。 */
  readonly riverFrame: readonly [THREE.Line, THREE.Line];
  readonly display: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  /** 中央の表示（点数・風・局・残り）を描き直す。 */
  paintDisplay(
    frame: Pick<TableFrame, "snapshot" | "dealer" | "viewSeat" | "labels">,
  ): void;
}

// 卓と手前の手牌は別のシーンで、照明も別々に持つ。牌の形は共有し、それぞれのカメラで描く。
export function createTableScene(renderer: THREE.WebGLRenderer): TableScene {
  const resources = createResources();
  const { keep } = resources;
  const scene = new THREE.Scene(),
    camera = new THREE.PerspectiveCamera(55, 1, 0.1, 160),
    table = new THREE.Group(),
    pieces = new THREE.Group();
  function mesh(
    w: number,
    h: number,
    d: number,
    r: number,
    b: number,
    material: THREE.Material,
    x = 0,
    y = 0,
    z = 0,
    parent: THREE.Object3D = table,
  ) {
    return resources.mesh(w, h, d, r, b, material, x, y, z, parent);
  }
  scene.add(table, pieces);
  camera.up.set(0, 0, 1);
  // 手前の手牌は、牌の形とマテリアルを卓と共有し、専用のカメラで正面から描く。スマホでも牌面が読めるようにするため。
  // 画角と手前・奥の面は、収め方が決める。
  const handScene = new THREE.Scene(),
    handCamera = new THREE.PerspectiveCamera(),
    handGroup = new THREE.Group();
  handScene.add(handGroup);
  handCamera.up.set(0, 0, 1);
  const handLight = new THREE.DirectionalLight(0xfff8ed, 2.5);
  handLight.position.set(-9, -8, 18);
  handLight.castShadow = true;
  keep(handLight.shadow);
  handLight.shadow.mapSize.set(1024, 1024);
  Object.assign(handLight.shadow.camera, {
    left: -11,
    right: 11,
    top: 7,
    bottom: -7,
    near: 1,
    far: 40,
  });
  handLight.shadow.normalBias = 0.018;
  handLight.shadow.bias = -0.0001;
  handScene.add(handLight);
  const contact = new THREE.Mesh(
    keep(new THREE.PlaneGeometry(40, 12)),
    keep(new THREE.ShadowMaterial({ opacity: 0.26 })),
  );
  contact.position.set(0, -3, 0.07);
  contact.receiveShadow = true;
  handScene.add(contact);
  const handHemi = new THREE.HemisphereLight(0xf2f8ff, 0x30455a, 2.5);
  handHemi.position.set(0, 0, 1);
  handScene.add(handHemi);
  const hemi = new THREE.HemisphereLight(0xf0f7ff, 0x283d53, 2.6);
  hemi.position.set(0, 0, 1);
  scene.add(hemi);
  const key = new THREE.DirectionalLight(0xfff8e9, 2.6);
  key.position.set(-16, 7, 38);
  key.castShadow = true;
  keep(key.shadow);
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, {
    left: -22,
    right: 22,
    top: 22,
    bottom: -22,
    near: 1,
    far: 85,
  });
  key.shadow.bias = -0.0001;
  key.shadow.normalBias = 0.017;
  key.shadow.radius = 2;
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xbad9ff, 0.9);
  fill.position.set(14, -15, 22);
  scene.add(fill);
  const materials: TableMaterials = {
    ivory: keep(
      new THREE.MeshPhysicalMaterial({
        color: 0xf4f4ec,
        roughness: 0.25,
        clearcoat: 0.6,
        clearcoatRoughness: 0.23,
      }),
    ),
    back: keep(
      new THREE.MeshPhysicalMaterial({
        color: 0x70c7e2,
        roughness: 0.28,
        clearcoat: 0.65,
        clearcoatRoughness: 0.22,
      }),
    ),
    rail: keep(
      new THREE.MeshPhysicalMaterial({
        color: 0x30373e,
        roughness: 0.35,
        metalness: 0.25,
        clearcoat: 0.25,
      }),
    ),
    trim: keep(
      new THREE.MeshStandardMaterial({
        color: 0x73808c,
        roughness: 0.3,
        metalness: 0.6,
      }),
    ),
    case: keep(
      new THREE.MeshStandardMaterial({
        color: 0x48535f,
        roughness: 0.43,
        metalness: 0.28,
      }),
    ),
    black: keep(
      new THREE.MeshPhysicalMaterial({
        color: 0x050e19,
        roughness: 0.55,
        clearcoat: 0,
        specularIntensity: 0.12,
        envMapIntensity: 0.02,
      }),
    ),
  };
  // ツモ切りの牌は本体だけをグレーにし、絵柄と赤牌の色はそのまま残す。
  const tsumogiriBody = [
    keep(
      new THREE.MeshPhysicalMaterial({
        color: 0x858b92,
        roughness: 0.4,
        clearcoat: 0.2,
        clearcoatRoughness: 0.35,
      }),
    ),
    keep(
      new THREE.MeshPhysicalMaterial({
        color: 0x68717b,
        roughness: 0.48,
        clearcoat: 0.12,
        clearcoatRoughness: 0.4,
      }),
    ),
  ];
  // 卓の布は小さな織り目の模様を作り、繰り返して貼る。
  const fabric = document.createElement("canvas");
  fabric.width = fabric.height = 512;
  const fc = fabric.getContext("2d")!;
  let seed = 9271;
  const rnd = () => (seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296;
  function paintFabric(color: string) {
    const rgb = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16)),
      d = fc.createImageData(512, 512);
    seed = 9271;
    for (let i = 0; i < d.data.length; i += 4) {
      const n = (rnd() + rnd() - 1) * 7;
      d.data[i] = rgb[0]! + n;
      d.data[i + 1] = rgb[1]! + n;
      d.data[i + 2] = rgb[2]! + n;
      d.data[i + 3] = 255;
    }
    fc.putImageData(d, 0, 0);
    fc.lineWidth = 0.5;
    for (let i = 0; i < 13000; i++) {
      const x = rnd() * 512,
        y = rnd() * 512;
      fc.strokeStyle = rnd() > 0.5 ? "#93b3d010" : "#05132a1a";
      fc.beginPath();
      fc.moveTo(x, y);
      fc.lineTo(x + 1.5, y + 0.4);
      fc.stroke();
    }
  }
  paintFabric("#0b203e");
  const fabricTex = keep(new THREE.CanvasTexture(fabric));
  fabricTex.colorSpace = THREE.SRGBColorSpace;
  fabricTex.wrapS = fabricTex.wrapT = THREE.RepeatWrapping;
  fabricTex.repeat.set(3, 3);
  fabricTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const felt = keep(
    new THREE.MeshStandardMaterial({
      map: fabricTex,
      bumpMap: fabricTex,
      bumpScale: 0.025,
      roughness: 1,
    }),
  );
  const feltSurface = mesh(
    FELT_SIZE,
    FELT_SIZE,
    0.1,
    FELT_CORNER,
    0.018,
    felt,
    0,
    0,
    -0.025,
  );
  // 卓の枠。卓面を囲む正方形で、4 つの辺に同じ縁と細い線を付ける。
  const tableFrame = new THREE.Group();
  table.add(tableFrame);
  mesh(30.7, 30.7, 1.2, 0.65, 0.18, materials.rail, 0, 0, -1.15, tableFrame);
  mesh(28.6, 28.6, 0.17, 0.5, 0.05, materials.black, 0, 0, -0.12, tableFrame);
  for (const side of [-1, 1]) {
    const rail = side * 14.85,
      trim = side * 14.2;
    mesh(
      1.32,
      28.5,
      0.52,
      0.35,
      0.13,
      materials.rail,
      rail,
      0,
      -0.05,
      tableFrame,
    );
    mesh(
      28.5,
      1.32,
      0.52,
      0.35,
      0.13,
      materials.rail,
      0,
      rail,
      -0.05,
      tableFrame,
    );
    mesh(
      0.075,
      27.9,
      0.07,
      0.035,
      0.014,
      materials.trim,
      trim,
      0,
      0.12,
      tableFrame,
    );
    mesh(
      27.9,
      0.075,
      0.07,
      0.035,
      0.014,
      materials.trim,
      0,
      trim,
      0.12,
      tableFrame,
    );
  }
  const seamMat = keep(
    new THREE.LineBasicMaterial({
      color: 0x4d7599,
      transparent: true,
      opacity: 0.23,
    }),
  );
  const frameGeometry = keep(new THREE.BufferGeometry()).setFromPoints(
    [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
      [-1, -1],
    ].map(([x, y]) => new THREE.Vector3(x, y, 0)),
  );
  const frameLine = () => {
    const line = new THREE.Line(frameGeometry, seamMat);
    line.position.z = 0.09;
    table.add(line);
    return line;
  };
  const riverFrame: [THREE.Line, THREE.Line] = [frameLine(), frameLine()];
  const displayCanvas = document.createElement("canvas");
  displayCanvas.width = displayCanvas.height = CENTER_CANVAS_SIZE;
  const dc = displayCanvas.getContext("2d")!,
    displayTex = keep(new THREE.CanvasTexture(displayCanvas));
  displayTex.colorSpace = THREE.SRGBColorSpace;
  displayTex.anisotropy = 8;
  const centerGroup = new THREE.Group();
  table.add(centerGroup);
  mesh(5.65, 5.65, 0.35, 0.28, 0.075, materials.black, 0, 0, 0.06, centerGroup);
  mesh(5.5, 5.5, 0.32, 0.23, 0.055, materials.case, 0, 0, 0.22, centerGroup);
  const display = new THREE.Mesh(
    keep(new THREE.PlaneGeometry(CENTER_DISPLAY_SIZE, CENTER_DISPLAY_SIZE)),
    keep(new THREE.MeshBasicMaterial({ map: displayTex, toneMapped: false })),
  );
  display.position.z = CENTER_DISPLAY_Z;
  centerGroup.add(display);
  function paintDisplay({
    snapshot,
    dealer,
    viewSeat,
    labels,
  }: Pick<TableFrame, "snapshot" | "dealer" | "viewSeat" | "labels">) {
    const active = snapshot.activeSeat;
    dc.clearRect(0, 0, CENTER_CANVAS_SIZE, CENTER_CANVAS_SIZE);
    dc.fillStyle = "#414c59";
    dc.fillRect(0, 0, CENTER_CANVAS_SIZE, CENTER_CANVAS_SIZE);
    dc.strokeStyle = "#8b969e";
    dc.lineWidth = 2;
    dc.strokeRect(4, 4, 760, 760);
    const seats = snapshot.players.length;
    displaySeats(seats).forEach((offset, i) => {
      if (offset === null) return;
      const seat = seatAt(viewSeat, offset, seats);
      const player = snapshot.players[seat]!;
      dc.save();
      dc.translate(CENTER_CANVAS_SIZE / 2, CENTER_CANVAS_SIZE / 2);
      dc.rotate((-i * Math.PI) / 2);
      dc.fillStyle = active === seat ? "#9dd7e8" : "#697784";
      dc.fillRect(WIND_BOX.x, WIND_BOX.y, WIND_BOX.width, WIND_BOX.height);
      dc.fillStyle = active === seat ? "#112c40" : "#e1e8ec";
      dc.font = "bold 56px sans-serif";
      dc.textAlign = "center";
      dc.fillText(
        labels.winds[seatOffset(dealer, seat, seats)]!,
        WIND_BOX.x + WIND_BOX.width / 2,
        WIND_BOX.y + WIND_BOX.height / 2 + 19,
      );
      dc.fillStyle = "#081322";
      dc.fillRect(SCORE_BOX.x, SCORE_BOX.y, SCORE_BOX.width, SCORE_BOX.height);
      dc.fillStyle = "#f3d35e";
      dc.font = "bold 76px monospace";
      dc.fillText(String(player.score), 0, SCORE_BOX.y + SCORE_BOX.height - 10);
      // リーチ棒の置き場。表示の面より少し暗い色で、浅いくぼみに見せる。
      dc.fillStyle = "#353f4b";
      dc.strokeStyle = "#2a323d";
      dc.lineWidth = 2;
      dc.beginPath();
      dc.roundRect(
        RIICHI_SLOT.x,
        RIICHI_SLOT.y,
        RIICHI_SLOT.width,
        RIICHI_SLOT.height,
        RIICHI_SLOT.corner,
      );
      dc.fill();
      dc.stroke();
      dc.restore();
    });
    dc.fillStyle = "#222c39";
    dc.fillRect(185, 185, 398, 398);
    dc.strokeStyle = "#6e7b89";
    dc.lineWidth = 5;
    dc.strokeRect(185, 185, 398, 398);
    dc.fillStyle = "#071626";
    dc.fillRect(224, 224, 320, 320);
    dc.fillStyle = "#87e7f4";
    dc.font = "bold 64px sans-serif";
    dc.textAlign = "center";
    dc.fillText(labels.round, CENTER_CANVAS_SIZE / 2, 320);
    dc.font = "bold 112px monospace";
    dc.fillText(String(snapshot.remaining), CENTER_CANVAS_SIZE / 2, 442);
    dc.fillStyle = "#9ab9c8";
    dc.font = "36px sans-serif";
    dc.fillText(labels.remaining, CENTER_CANVAS_SIZE / 2, 495);
    displayTex.needsUpdate = true;
  }
  return {
    resources,
    scene,
    camera,
    table,
    pieces,
    handScene,
    handCamera,
    handGroup,
    materials,
    tsumogiriBody,
    tableFrame,
    feltSurface,
    fabricTex,
    centerGroup,
    riverFrame,
    display,
    paintDisplay,
  };
}
