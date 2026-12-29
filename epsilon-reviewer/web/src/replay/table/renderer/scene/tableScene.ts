import {
  BufferGeometry,
  Line,
  LineBasicMaterial,
  Mesh,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  ShadowMaterial,
  Vector3,
} from "three";
import type { Surface } from "../camera/framing.ts";
import { DISPLAY_CASE } from "../geometry/centerDisplay.ts";
import type { TableDimensions } from "../geometry/dimensions.ts";
import { FELT } from "../geometry/metrics.ts";
import { RIVER_FRAME } from "../geometry/river.ts";
import { createCenterDisplay, type CenterDisplay } from "./centerDisplay.ts";
import { createFelt } from "./felt.ts";
import { createHandLights, createTableLights } from "./lights.ts";
import { createMaterials, type TableMaterials } from "./materials.ts";
import { createResources, type Resources } from "./resources.ts";
import { createRim } from "./rim.ts";

/** シーンと、それを映すカメラ。 */
export interface Stage {
  readonly scene: Scene;
  readonly camera: PerspectiveCamera;
}

export interface TableScene {
  readonly resources: Resources;
  readonly materials: TableMaterials;
  readonly table: Stage;
  /** 見ている席の手牌。牌の形と素材を卓と共有し、専用のカメラで、スマホでも牌面が読める大きさに映す。 */
  readonly hand: Stage;
  readonly display: CenterDisplay;
  /**
   * 卓の枠・布・中央の表示・河を囲む線を、牌の並びに合わせる。
   *
   * @param expansion 卓を広げる倍率
   */
  shape(dimensions: TableDimensions, surface: Surface, expansion: number): void;
}

/** 上を z の向きにしたカメラ。画角と手前・奥の面は、収め方が決める。 */
function uprightCamera(near?: number, far?: number): PerspectiveCamera {
  const camera = new PerspectiveCamera(50, 1, near, far);
  camera.up.set(0, 0, 1);
  return camera;
}

/** @param anisotropy 布の模様を斜めから見るときの、異方性フィルターの強さ */
export function createTableScene(anisotropy: number): TableScene {
  const resources = createResources(),
    { keep } = resources,
    materials = createMaterials(keep),
    table: Stage = { scene: new Scene(), camera: uprightCamera(0.1, 160) },
    hand: Stage = { scene: new Scene(), camera: uprightCamera() };

  const felt = createFelt(keep, anisotropy),
    feltSurface = resources.box(
      {
        width: FELT.size,
        height: FELT.size,
        depth: 0.1,
        corner: FELT.corner,
        bevel: 0.018,
      },
      felt.material,
    ),
    rim = createRim(resources, materials),
    display = createCenterDisplay(resources, materials),
    riverLines = createRiverLines(keep);
  feltSurface.position.z = -0.025;
  table.scene.add(
    ...createTableLights(keep),
    feltSurface,
    rim,
    ...riverLines,
    display.group,
  );

  const ground = new Mesh(
    keep(new PlaneGeometry(40, 12)),
    keep(new ShadowMaterial({ opacity: 0.26 })),
  );
  ground.position.set(0, -3, 0.07);
  ground.receiveShadow = true;
  hand.scene.add(...createHandLights(keep), ground);

  return {
    resources,
    materials,
    table,
    hand,
    display,
    shape(dimensions, surface, expansion) {
      const [feltX, feltY] = surface.felt ?? [expansion, expansion],
        center = dimensions.centerWidth / DISPLAY_CASE;
      rim.visible = surface.framed;
      rim.scale.set(expansion, expansion, 1);
      feltSurface.scale.set(feltX, feltY, 1);
      felt.weave(...surface.weave);
      display.group.scale.set(center, center, 1);
      riverLines.forEach((line, i) => {
        const half =
          dimensions.river.outer + RIVER_FRAME.gap + i * RIVER_FRAME.width;
        line.scale.set(half, half, 1);
      });
    },
  };
}

/** 卓面の河を囲む 2 本の細い線（内側・外側）。中心から辺までが 1 の四角で描き、河の大きさに合わせて広げる。 */
function createRiverLines(keep: Resources["keep"]): Line[] {
  const material = keep(
      new LineBasicMaterial({
        color: 0x4d7599,
        transparent: true,
        opacity: 0.23,
      }),
    ),
    square = keep(new BufferGeometry()).setFromPoints(
      [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
      ].map(([x, y]) => new Vector3(x, y, 0)),
    );
  return [0, 1].map(() => {
    const line = new Line(square, material);
    line.position.z = 0.09;
    return line;
  });
}
