import assert from "node:assert/strict";
import test from "node:test";
import {
  local,
  tableDimensions,
} from "../../src/features/replay/table/renderer/projection.ts";
import {
  ADDED_KAN_REACH,
  nukiTilePosition,
  RIVER_FRAME,
  RIVER_ROW_TILES,
  RIVER_ROWS,
} from "../../src/features/replay/table/renderer/tileLayout.ts";
import { LONG_RIVER } from "./table-fixtures.mjs";

const SEATS = ["south", "east", "north", "west"];

// 席から見た座標の中心と幅・奥行きの四角を、卓の座標の四角に直す。
function tableBox(seat, x, y, width, depth) {
  const a = local(seat, x - width / 2, y - depth / 2),
    b = local(seat, x + width / 2, y + depth / 2);
  return {
    minX: Math.min(a.x, b.x),
    maxX: Math.max(a.x, b.x),
    minY: Math.min(a.y, b.y),
    maxY: Math.max(a.y, b.y),
  };
}

// 河を囲む外の線までの、卓の中心からの距離。
const frameOuter = (d) => d.riverOuter + RIVER_FRAME.gap + RIVER_FRAME.width;

// 2 つの四角が、間を gap 以上あけて離れているか。
const apart = (p, q, gap) =>
  p.maxX + gap <= q.minX ||
  q.maxX + gap <= p.minX ||
  p.maxY + gap <= q.minY ||
  q.maxY + gap <= p.minY;

test("river rows sit in the middle of the centre display with the same room on both sides", () => {
  for (const layout of ["portrait", "desktop"]) {
    const d = tableDimensions(layout),
      left = d.riverStart - d.riverWidth / 2,
      right = d.riverStart + 5 * d.pitchX + d.riverWidth / 2;
    assert.ok(Math.abs(left + right) < 1e-9, layout);
    assert.ok(right < d.centerWidth / 2, layout);
  }
});

test("rivers of up to twenty-two tiles with a riichi tile in every row stay inside the river frame, and every north set aside stays off the frame lines, apart from the other seats' tiles, from every row of tiles and from its own river", () => {
  const full = RIVER_ROWS * RIVER_ROW_TILES;
  for (const layout of ["portrait", "desktop"])
    for (let riverTiles = full; riverTiles <= LONG_RIVER; riverTiles++) {
      const d = tableDimensions(layout),
        w = d.riverWidth,
        longer = riverTiles - full,
        label = `${layout}, ${riverTiles} river tiles`;
      // 席ごとの河（どの段も、立直の横向きの牌で幅の 1/3 だけ右へ伸びた形）を、3 段の 6 枚と、3 段目の 7 枚目から先に
      // 分けて取る。
      const left = d.riverStart - w / 2,
        right = d.riverStart + 5 * d.pitchX + w / 2 + w / 3,
        third = -d.riverRadius - 2 * d.pitchY;
      const rivers = SEATS.map((seat) => [
        tableBox(
          seat,
          (left + right) / 2,
          -d.riverRadius - d.pitchY,
          right - left,
          2 * d.pitchY + (4 / 3) * w,
        ),
        ...(longer > 0
          ? [
              tableBox(
                seat,
                right + (longer * d.pitchX) / 2,
                third,
                longer * d.pitchX,
                (4 / 3) * w,
              ),
            ]
          : []),
      ]);
      // 抜いた北。縦の画面では、3 段目の伸びた牌と合わせて、隅に 4 枚分まで（線の内に収まる数）。
      const count = layout === "portrait" ? 4 - longer : 4;
      const norths = SEATS.map((seat) =>
        Array.from({ length: count }, (_, index) => {
          const { x, y } = nukiTilePosition(index, riverTiles, d);
          return tableBox(seat, x, y, w, (4 / 3) * w);
        }),
      );
      // 河を囲む線は、河の外の端のすぐ外に 2 本引く。河は線の内にある。北は線の内か、外の線の外にあり、線に掛からない。
      const reach = (box) => Math.max(-box.minX, box.maxX, -box.minY, box.maxY);
      for (const box of rivers.flat())
        assert.ok(
          reach(box) <= d.riverOuter + 1e-9,
          `${label}: a river tile crosses the river frame`,
        );
      for (const box of norths.flat())
        assert.ok(
          reach(box) <= d.riverOuter + 1e-9 ||
            Math.max(box.minX, -box.maxX, box.minY, -box.maxY) > frameOuter(d),
          `${label}: a north lies on the river frame`,
        );
      const tiles = SEATS.map((_, seat) => [...rivers[seat], ...norths[seat]]);
      tiles.forEach((mine, seat) =>
        tiles.slice(seat + 1).forEach((theirs) => {
          for (const p of mine)
            for (const q of theirs)
              assert.ok(
                apart(p, q, w / 3),
                `${label}: tiles of two seats come within a third of a tile`,
              );
        }),
      );
      // 北は、自分の河（3 段目の伸びた牌を含む）からも離れる。縦の画面では線の内で牌の幅の 1/3、横長の画面では河との
      // 間に線を 2 本挟む。
      const own =
        layout === "portrait" ? w / 3 : RIVER_FRAME.gap + RIVER_FRAME.width;
      SEATS.forEach((_, seat) => {
        for (const p of norths[seat])
          for (const q of rivers[seat])
            assert.ok(
              apart(p, q, own),
              `${label}: a north comes nearer than ${own.toFixed(3)} to its own river`,
            );
      });
      // 列の牌が来うる所は、席の範囲の幅で、列の外の端から、加槓で足した牌の卓の中央の側の端まで。
      const far = d.opponentRadius + (2 / 3) * d.opponentScale,
        near = d.opponentRadius - ADDED_KAN_REACH * d.opponentScale;
      for (const [seat, slot] of Object.entries(d.opponentSlots)) {
        const row = tableBox(
          seat,
          (slot.left + slot.right) / 2,
          -(far + near) / 2,
          slot.right - slot.left,
          far - near,
        );
        for (const box of norths.flat())
          assert.ok(
            apart(box, row, w / 4),
            `${label}: a north comes within a quarter of a tile of the ${seat} row`,
          );
      }
    }
});

test("on a landscape table set-aside norths lie just outside the river frame, the first beyond its right corner and the rest leftwards along the owner's side, whatever the river's length, and on a portrait table in the corner between the river and the next seat's river, after the tiles of a third row longer than six", () => {
  const full = RIVER_ROWS * RIVER_ROW_TILES;
  for (const riverTiles of [0, full, LONG_RIVER]) {
    const d = tableDimensions("desktop"),
      half = d.riverWidth / 2,
      depth = (d.riverWidth * 2) / 3,
      outer = frameOuter(d),
      label = `desktop, ${riverTiles} river tiles`;
    const positions = [0, 1, 2, 3].map((index) =>
      nukiTilePosition(index, riverTiles, d),
    );
    assert.deepEqual(
      positions,
      [0, 1, 2, 3].map((index) => nukiTilePosition(index, 0, d)),
      label,
    );
    // 1 枚目は右の線より右にあり、線から少しだけ離れる。
    const clearance = positions[0].x - half - outer;
    assert.ok(clearance > 0.05 && clearance < d.riverWidth / 4, label);
    for (const [index, { x, y }] of positions.entries()) {
      // どの牌も、席の側の線より席に近い所で、線から同じだけ離れる。
      assert.ok(Math.abs(-(y + depth) - outer - clearance) < 1e-9, label);
      if (index > 0)
        assert.ok(
          Math.abs(positions[index - 1].x - x - d.pitchX) < 1e-9,
          label,
        );
      // 席の側の端は、上家と下家の列の手前の端（カメラが収める卓の手前の端）から、線との間より先へは出ない。
      assert.ok(-(y - depth) <= d.tableRiverOuter + clearance, label);
    }
  }
  const d = tableDimensions("portrait");
  const half = d.riverWidth / 2;
  const depth = (d.riverWidth * 2) / 3;
  const riverRight = d.riverStart + 5 * d.pitchX + half;
  // 下家（east）の河は、卓の座標で y が河の始まりの牌の手前の縁より奥にある。
  const nextRiverNear = local("east", d.riverStart - half, 0).y;
  const positions = [0, 1, 2, 3].map((index) => nukiTilePosition(index, 0, d));
  assert.ok(positions[0].x - half > riverRight + d.riverWidth / 3);
  for (const [index, { x, y }] of positions.entries()) {
    assert.equal(y, -d.riverRadius - 2 * d.pitchY);
    if (index > 0)
      assert.ok(Math.abs(x - positions[index - 1].x - d.pitchX) < 1e-9);
    assert.ok(y + depth < nextRiverNear - d.riverWidth);
    assert.ok(x + half < d.opponentRadius - depth);
  }
  // 3 段目が 6 枚までなら北は同じ所にあり、7 枚目から先は、伸びた枚数だけ河の牌の間隔で右へずれる。
  for (let riverTiles = 0; riverTiles <= LONG_RIVER; riverTiles++) {
    const shift = Math.max(0, riverTiles - full) * d.pitchX;
    for (const [index, { x, y }] of positions.entries()) {
      const moved = nukiTilePosition(index, riverTiles, d);
      assert.ok(
        Math.abs(moved.x - x - shift) < 1e-9 && moved.y === y,
        `portrait, ${riverTiles} river tiles: north ${index} is not after the river`,
      );
    }
  }
});
