import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  projectPoint,
  screenHull,
  tableDimensions,
} from "../../src/features/replay/table/renderer/projection.ts";
import {
  HAND_FACE_LIFT,
  HAND_TILE_REACH,
  TILE_BASE_Z,
} from "../../src/features/replay/table/renderer/tableMetrics.ts";
import {
  concealedTileX,
  placeOwnMelds,
  PLAYER_ROW_CENTER,
  PLAYER_ROW_MARGIN,
  PLAYER_ROW_WIDTH,
  playerRowSpan,
  RIVER_FRAME,
} from "../../src/features/replay/table/renderer/tileLayout.ts";
import {
  EPSILON,
  formOf,
  makeMeld,
  makeProjectionSnapshot,
  makeTileProjectionFixture,
  MELD_ROWS,
  SCREEN_SIZES,
} from "./table-fixtures.mjs";

const ROWS = MELD_ROWS.filter((melds) => melds.length > 0);

/** 試験の画面の大きさに、卓が画面の幅より狭く映る縦の小さい電話を足したもの。 */
const SIZES = [
  ...SCREEN_SIZES,
  [320, 568, "portrait"],
  [360, 640, "portrait"],
  [375, 667, "portrait"],
  [320, 568, "portrait", true],
];

/**
 * 自家の列を置く幅（対局でいちばん長い列を置く幅）ごとの副露の組。幅は、既定の幅・18・その副露を手牌の列に並べたときの
 * 幅（いちばん狭い幅）。狭い幅では手牌の牌が大きく映る。
 */
function rowsByWidth() {
  const groups = new Map();
  for (const melds of ROWS)
    for (const rowWidth of new Set([
      PLAYER_ROW_WIDTH,
      18,
      playerRowSpan(melds),
    ]))
      if (playerRowSpan(melds) <= rowWidth)
        groups.set(rowWidth, [...(groups.get(rowWidth) ?? []), melds]);
  return groups;
}

/** 親の中の、席 seat の種類 kind の牌。 */
const tilesOf = (parent, kind, seat = "south") =>
  parent.children.filter(
    (group) =>
      group.isGroup &&
      group.userData.kind === kind &&
      group.userData.seat === seat,
  );

/** 画面に映る牌の輪郭を囲む矩形（px）。 */
function hullBox(group, camera, width, height) {
  const { points } = screenHull(group, camera, width, height);
  const xs = points.map(([x]) => x),
    ys = points.map(([, y]) => y);
  return {
    left: Math.min(...xs),
    right: Math.max(...xs),
    top: Math.min(...ys),
    bottom: Math.max(...ys),
  };
}

/** 牌の卓の上の箱（x・y）。 */
function worldBox(group) {
  group.updateWorldMatrix(true, true);
  return new THREE.Box3().setFromObject(group);
}

const sizeLabel = (width, height, mode, sidebar) =>
  `${width}x${height} ${mode}${sidebar ? " sidebar" : ""}`;

/** 席 0 に副露 melds・北 nuki 枚の局面。 */
function ownMeldFrame(melds, nuki, mode, sidebar) {
  const snapshot = makeProjectionSnapshot(
    nuki ? [melds, [], []] : [melds, [], [], []],
    0,
  );
  snapshot.players[0].nuki = nuki;
  return {
    snapshot,
    event: { eventType: "tsumo", actor: 0 },
    viewSeat: 0,
    reveal: false,
    form: formOf(mode, sidebar),
    animateDraw: false,
  };
}

test("own melds lie on the felt in the table's near right corner, show their front edge on the hand's bottom line, end inside the right side row unless the corner is too narrow, keep half a hand tile from the draw slot and lay an added kan tile on the felt right behind its called tile", () => {
  let extended = 0;
  for (const [rowWidth, rows] of rowsByWidth()) {
    const fixture = makeTileProjectionFixture(rowWidth);
    try {
      for (const [width, height, mode, sidebar] of SIZES) {
        fixture.fit(width, height, mode, sidebar);
        const d = tableDimensions(mode),
          s = d.opponentScale,
          frame = d.riverOuter + RIVER_FRAME.gap + RIVER_FRAME.width,
          { camera, handCamera } = fixture.table;
        const onRow = (x) =>
          projectPoint(
            new THREE.Vector3(
              x,
              -HAND_TILE_REACH,
              TILE_BASE_Z + HAND_FACE_LIFT,
            ),
            handCamera,
            width,
            height,
          ).x;
        const handTile = onRow(1) - onRow(0),
          rowRight = onRow(
            PLAYER_ROW_CENTER + rowWidth / 2 - PLAYER_ROW_MARGIN / 2,
          );
        for (const melds of rows)
          for (const nuki of mode === "desktop" ? [0, 2] : [0]) {
            const label = `${sizeLabel(width, height, mode, sidebar)}, row ${rowWidth}, ${melds.map((m) => m.type).join(" ")}, ${nuki} norths`;
            fixture.layer.update(ownMeldFrame(melds, nuki, mode, sidebar));
            const hand = tilesOf(fixture.table.handGroup, "hand"),
              exposed = tilesOf(fixture.table.pieces, "meld");
            assert.equal(tilesOf(fixture.table.handGroup, "meld").length, 0);
            assert.equal(
              exposed.length,
              melds.reduce((sum, meld) => sum + meld.tiles.length, 0),
              label,
            );
            const placed = placeOwnMelds(
              melds,
              d,
              fixture.anchors().handLine,
              rowWidth,
            );
            assert.ok(placed.scale <= s + EPSILON, label);
            // どの牌も卓面に置き、積まない。加槓で足した牌は、鳴いた牌の奥の卓面に置く。
            for (const group of exposed)
              assert.ok(
                Math.abs(group.position.z - TILE_BASE_Z) < EPSILON,
                label,
              );
            const behind = exposed.filter((g) =>
                placed.melds.some(
                  (m) =>
                    m.added && m.x === g.position.x && m.y === g.position.y,
                ),
              ),
              front = exposed.filter((g) => !behind.includes(g));
            assert.equal(
              behind.length,
              melds.filter((m) => m.type === "KAKAN").length,
              label,
            );
            // 加槓の牌を除くどの牌も、手前の下の辺が手牌の牌面の下の辺と同じ高さに映る。
            const handBottom = Math.max(
              ...hand.map((g) => hullBox(g, handCamera, width, height).bottom),
            );
            const boxes = exposed.map((g) => hullBox(g, camera, width, height));
            for (const group of front)
              assert.ok(
                Math.abs(
                  hullBox(group, camera, width, height).bottom - handBottom,
                ) < 0.5,
                `${label}: front edge off the hand's bottom line`,
              );
            // 卓面の手前の辺では、手牌のツモ牌の入る所の右の端から手牌の牌 0.5 枚以上離れる。牌の上の面の角は遠近で
            // 少し外へ広がって映るが、画面でも手牌には掛からず、画面の内にある。
            const drawRight = onRow(
                concealedTileX(
                  13 - 3 * melds.length,
                  true,
                  hand[0].position.x,
                ) +
                  1 / 2,
              ),
              footLeft = projectPoint(
                new THREE.Vector3(
                  Math.min(...exposed.map((g) => worldBox(g).min.x)),
                  fixture.anchors().handLine.line,
                  TILE_BASE_Z,
                ),
                camera,
                width,
                height,
              ).x;
            assert.ok(
              footLeft - drawRight >= 0.5 * handTile - 1e-6,
              `${label}: too close to the draw slot`,
            );
            // 最初の副露の右の端は、下家の列の線から牌 0.5 枚離した所。角に入りきらない画面では、他家の列と同じ牌の
            // 幅で入る所まで、自家の列を置く幅の右の端を越えずに延ばし、そこでも入らなければ縮める。
            const corner = d.opponentRadius - (2 / 3 + 0.5) * s,
              end = Math.max(...exposed.map((g) => worldBox(g).max.x));
            if (Math.abs(end - corner) > 1e-6) {
              extended++;
              assert.ok(end > corner, `${label}: short of the corner`);
              const footRight = projectPoint(
                new THREE.Vector3(
                  end,
                  fixture.anchors().handLine.line,
                  TILE_BASE_Z,
                ),
                camera,
                width,
                height,
              ).x;
              assert.ok(footRight <= rowRight + 1e-6, label);
              assert.ok(
                Math.abs(footLeft - drawRight - 0.5 * handTile) < 1e-6 &&
                  (Math.abs(placed.scale - s) < EPSILON ||
                    Math.abs(footRight - rowRight) < 1e-6),
                `${label}: extended further than the melds need`,
              );
            }
            assert.ok(
              Math.min(...boxes.map((b) => b.left)) > drawRight,
              `${label}: over the draw slot`,
            );
            assert.ok(Math.max(...boxes.map((b) => b.right)) <= width, label);
            // 河を囲む線の手前にあり、卓の上のほかの牌（北・河・他家の列）には重ならない。
            const others = fixture.table.pieces.children
              .filter(
                (g) =>
                  g.isGroup &&
                  g.userData.kind &&
                  !(g.userData.seat === "south" && g.userData.kind === "meld"),
              )
              .map(worldBox);
            for (const group of exposed) {
              const box = worldBox(group);
              assert.ok(box.max.y < -frame, `${label}: past the river frame`);
              for (const other of others)
                assert.ok(
                  box.max.x <= other.min.x + EPSILON ||
                    other.max.x <= box.min.x + EPSILON ||
                    box.max.y <= other.min.y + EPSILON ||
                    other.max.y <= box.min.y + EPSILON,
                  `${label}: meld on another tile`,
                );
            }
            // 加槓で足した牌は横向きで、鳴いた横向きの牌のすぐ奥（重ならず、間は牌 0.05 枚未満）にある。
            for (const group of behind) {
              const box = worldBox(group),
                below = front.find(
                  (g) =>
                    g.position.x === group.position.x && g.rotation.z !== 0,
                );
              assert.ok(below, label);
              assert.ok(group.rotation.z !== 0, label);
              const called = worldBox(below);
              assert.ok(box.min.y >= called.max.y - EPSILON, label);
              assert.ok(
                box.min.y - called.max.y < 0.05 * placed.scale,
                `${label}: the added tile must touch its called tile`,
              );
            }
          }
      }
    } finally {
      fixture.dispose();
    }
  }
  assert.ok(extended > 0, "no screen needed to extend the corner");
});

test("own melds follow the hand's bottom line when the screen changes and the position does not", () => {
  const fixture = makeTileProjectionFixture();
  try {
    const frame = ownMeldFrame([makeMeld("PON", 1)], 0, "desktop", false),
      fronts = [];
    for (const [width, height] of [
      [1920, 1080],
      [922, 430],
    ]) {
      fixture.fit(width, height, "desktop", false);
      fixture.layer.update(frame);
      const { line } = fixture.anchors().handLine,
        s = tableDimensions("desktop").opponentScale,
        upright = tilesOf(fixture.table.pieces, "meld").filter(
          (g) => g.rotation.z === 0,
        );
      for (const group of upright)
        assert.ok(Math.abs(group.position.y - (2 / 3) * s - line) < EPSILON);
      fronts.push(line);
    }
    assert.ok(Math.abs(fronts[0] - fronts[1]) > 0.01);
  } finally {
    fixture.dispose();
  }
});
