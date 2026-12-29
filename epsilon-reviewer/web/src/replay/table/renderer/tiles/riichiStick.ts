import { CircleGeometry, Group, Mesh, MeshBasicMaterial } from "three";
import type { SeatSlot } from "../../../document/seats.ts";
import {
  DISPLAY,
  DISPLAY_CASE,
  DISPLAY_PIXEL,
  displayPoint,
  RIICHI_STICK,
} from "../geometry/centerDisplay.ts";
import type { TableDimensions } from "../geometry/dimensions.ts";
import type { TableMaterials } from "../scene/materials.ts";
import type { Resources } from "../scene/resources.ts";

/**
 * リーチ棒を作る関数を返す。牌と同じ白の細長い棒の真ん中に赤い点を付け、中央の表示の、その席の置き場の溝に置く。
 * 置く座標は中央の表示の中の物なので、表示の子にする。
 */
export function createStickMaker(
  { keep, box }: Resources,
  materials: TableMaterials,
): (slot: SeatSlot, dimensions: TableDimensions, elevation: number) => Group {
  const { x, y, width, height, corner, dot, thickness } = RIICHI_STICK,
    dotGeometry = keep(new CircleGeometry((dot / 2) * DISPLAY_PIXEL, 32)),
    dotMaterial = keep(new MeshBasicMaterial({ color: 0xd8342c }));
  return (slot, { centerWidth }, elevation) => {
    const stick = new Group(),
      body = box(
        {
          width: width * DISPLAY_PIXEL,
          height: height * DISPLAY_PIXEL,
          depth: thickness,
          corner: corner * DISPLAY_PIXEL,
          bevel: thickness / 3,
        },
        materials.tile.front,
      ),
      point = new Mesh(dotGeometry, dotMaterial),
      at = displayPoint(slot, x + width / 2, y + height / 2),
      // 棒の上の面は、厚みの分だけカメラから遠い側へずれて見える。そのずれの半分だけカメラの側に置き、見える棒の
      // 真ん中を置き場の真ん中に合わせる。表示は高さを拡大しないので、ずれを表示の倍率で割って表示の座標に直す。
      nearer =
        thickness / Math.tan(elevation) / 2 / (centerWidth / DISPLAY_CASE);
    point.position.z = thickness + 0.002;
    stick.add(body, point);
    stick.rotation.z = at.angle;
    stick.position.set(at.x, at.y - nearer, DISPLAY.z);
    return stick;
  };
}
