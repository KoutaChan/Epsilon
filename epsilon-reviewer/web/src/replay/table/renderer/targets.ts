import { Box3, Mesh, Vector3, type BufferGeometry, type Object3D } from "three";
import { slottedSeats } from "../../document/seats.ts";
import { toScreen, type View } from "./camera/view.ts";
import { displayPoint, SCORE_BOX } from "./geometry/centerDisplay.ts";
import type { PlacedTiles } from "./tiles/tileLayer.ts";
import type { ScreenPoint, TableTargets } from "./types.ts";

// もしもで押せる所を卓と同じカメラで写し、画面上の多角形にする。DOM の当たり判定は、この形に合わせて重ねる。

const rounded = ({ x, y }: { x: number; y: number }): ScreenPoint => [
  Math.round(x * 10) / 10,
  Math.round(y * 10) / 10,
];

/** 単調鎖法で凸包を求める。返す点は時計回り（画面の y は下向き）に並ぶ。 */
function convexHull(points: readonly ScreenPoint[]): ScreenPoint[] {
  const sorted = points.toSorted((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o: ScreenPoint, a: ScreenPoint, b: ScreenPoint) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const chain = (list: readonly ScreenPoint[]) => {
    const hull: ScreenPoint[] = [];
    for (const point of list) {
      while (hull.length >= 2 && cross(hull.at(-2)!, hull.at(-1)!, point) <= 0)
        hull.pop();
      hull.push(point);
    }
    return hull.slice(0, -1);
  };
  return [...chain(sorted), ...chain(sorted.toReversed())];
}

/**
 * 牌が画面に映る輪郭と、カメラから牌の真ん中までの距離。輪郭は、牌の部品の箱を、箱の向きのまま写して求める。傾けて
 * 立てた手牌でも、牌の外の角を含まない。
 */
function outline(view: View, tile: Object3D) {
  const extent = new Box3(),
    corner = new Vector3(),
    points: ScreenPoint[] = [];
  tile.updateWorldMatrix(true, true);
  tile.traverse((part) => {
    if (!(part instanceof Mesh)) return;
    const geometry = part.geometry as BufferGeometry;
    if (!geometry.boundingBox) geometry.computeBoundingBox();
    const { min, max } = geometry.boundingBox!;
    for (const x of [min.x, max.x])
      for (const y of [min.y, max.y])
        for (const z of [min.z, max.z]) {
          corner.set(x, y, z).applyMatrix4(part.matrixWorld);
          extent.expandByPoint(corner);
          const at = toScreen(view, corner.x, corner.y, corner.z);
          points.push([at.x, at.y]);
        }
  });
  return {
    points: convexHull(points).map(([x, y]) => rounded({ x, y })),
    distance: extent.getCenter(corner).distanceTo(view.camera.position),
  };
}

/** 牌の輪郭をカメラから遠い順に並べる。輪郭が重なる所では、見えている近い牌の当たり判定が上に来る。 */
function outlines<P extends { readonly tile: Object3D }>(
  view: View,
  pieces: readonly P[],
): (Omit<P, "tile"> & { readonly points: readonly ScreenPoint[] })[] {
  return pieces
    .map(({ tile, ...piece }) => ({ piece, ...outline(view, tile) }))
    .sort((a, b) => b.distance - a.distance)
    .map(({ piece, points }) => ({ ...piece, points }));
}

/** 中央の表示の、席ごとの点数の欄。 */
function scoreTargets(
  view: View,
  screen: Object3D,
  viewSeat: number,
  seats: number,
): TableTargets["scores"] {
  const { x, y, width, height } = SCORE_BOX,
    corners: readonly ScreenPoint[] = [
      [x, y],
      [x + width, y],
      [x + width, y + height],
      [x, y + height],
    ];
  screen.updateWorldMatrix(true, false);
  return slottedSeats(viewSeat, seats).map(({ slot, seat }) => ({
    seat,
    points: corners.map(([cornerX, cornerY]) => {
      const at = displayPoint(slot, cornerX, cornerY),
        spot = screen.localToWorld(new Vector3(at.x, at.y, 0));
      return rounded(toScreen(view, spot.x, spot.y, spot.z));
    }),
  }));
}

/** もしもで押せる所を求める。 */
export function tableTargets(
  table: View,
  hand: View,
  tiles: Pick<PlacedTiles, "river" | "hand">,
  screen: Object3D,
  viewSeat: number,
  seats: number,
): TableTargets {
  return {
    rivers: outlines(table, tiles.river),
    hands: outlines(hand, tiles.hand),
    scores: scoreTargets(table, screen, viewSeat, seats),
  };
}
