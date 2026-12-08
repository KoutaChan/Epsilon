import { tileCopies } from "@epsilon-reviewer/protocol/tiles";
import { displaySeats } from "../../src/features/replay/model/seats.ts";
import test from "node:test";
import assert from "node:assert/strict";
import {
  ADDED_KAN_REACH,
  CALLED_ROW_WIDTH,
  concealedTileX,
  layoutPlayerRow,
  measurePlayerRowWidth,
  opponentRowSlot,
  placeOpponentRow,
  PLAYER_ROW_CENTER,
  PLAYER_ROW_WIDTH,
  playerRowSpan,
  RIVER_ROW_TILES,
  riverRowCount,
} from "../../src/features/replay/table/renderer/tileLayout.ts";
import {
  DESKTOP_OPPONENT_SHARE,
  DESKTOP_RIVER_SHARE,
  local,
  tableDimensions,
} from "../../src/features/replay/table/renderer/projection.ts";
import { meld } from "./fixtures.mjs";
import { EPSILON, MELD_ROWS, SEATS, makeMeld } from "./table-fixtures.mjs";

function tileBounds(seat, x, y, width, height, placement) {
  const corners = [-width / 2, width / 2].flatMap((dx) =>
    [-height / 2, height / 2].map((dy) => local(seat, x + dx, y + dy)),
  );
  return {
    minX: Math.min(...corners.map((p) => p.x)),
    maxX: Math.max(...corners.map((p) => p.x)),
    minY: Math.min(...corners.map((p) => p.y)),
    maxY: Math.max(...corners.map((p) => p.y)),
    seat,
    placement,
  };
}

function boundsOverlap(a, b) {
  return (
    a.minX < b.maxX - EPSILON &&
    a.maxX > b.minX + EPSILON &&
    a.minY < b.maxY - EPSILON &&
    a.maxY > b.minY + EPSILON
  );
}

function assertSeparatedTiles(tiles, label) {
  for (let i = 0; i < tiles.length; i++)
    for (let j = i + 1; j < tiles.length; j++)
      assert.equal(
        boundsOverlap(tiles[i], tiles[j]),
        false,
        `${label}: tiles ${i} and ${j} overlap`,
      );
}

/** 列の中の長さのまま置く形（自家の列）。 */
const OWN_ROW = { scale: 1, x: (x) => x };

function meldFootprints(row, seat, placed = OWN_ROW, radius = 0) {
  const { scale } = placed;
  return row.melds.map((p) =>
    tileBounds(
      seat,
      placed.x(p.x),
      p.y * scale - radius,
      (p.sideways ? 4 / 3 : 1) * scale,
      (p.sideways ? 1 : 4 / 3) * scale,
      p,
    ),
  );
}

function handFootprints(
  row,
  meldCount,
  seat,
  standing,
  phase,
  placed = OWN_ROW,
  radius = 0,
) {
  const count = 13 - 3 * meldCount,
    length = count + (phase === "before-draw" ? 0 : 1),
    { scale } = placed;
  return Array.from({ length }, (_, index) =>
    tileBounds(
      seat,
      placed.x(
        concealedTileX(
          index,
          phase === "after-draw" && index === count,
          row.handLeft,
        ),
      ),
      -radius,
      scale,
      (standing ? 0.61 : 4 / 3) * scale,
    ),
  );
}

function riverFootprints(seat, dimensions) {
  const w = dimensions.riverWidth,
    length = dimensions.riverRows * RIVER_ROW_TILES;
  return Array.from({ length }, (_, index) => {
    const riichi = index === length - 1;
    return tileBounds(
      seat,
      dimensions.riverStart +
        (index % RIVER_ROW_TILES) * dimensions.pitchX +
        (riichi ? w / 6 : 0),
      -dimensions.riverRadius -
        Math.floor(index / RIVER_ROW_TILES) * dimensions.pitchY,
      riichi ? (w * 4) / 3 : w,
      riichi ? w : (w * 4) / 3,
    );
  });
}

test("concealed tiles and base melds stay in one bounded row with added kans adjacent through draw and call phases", () => {
  const left = PLAYER_ROW_CENTER - PLAYER_ROW_WIDTH / 2;
  const right = PLAYER_ROW_CENTER + PLAYER_ROW_WIDTH / 2;
  for (const melds of MELD_ROWS) {
    const row = layoutPlayerRow(melds),
      exposed = meldFootprints(row, "south");
    assert.ok(row.width > 0 && row.width <= PLAYER_ROW_WIDTH);
    for (const phase of [
      "before-draw",
      "after-draw",
      ...(melds.length ? ["after-call"] : []),
    ]) {
      const hand = handFootprints(row, melds.length, "south", true, phase);
      const tiles = [...hand, ...exposed];
      assertSeparatedTiles(tiles, `${melds.map((m) => m.type)} ${phase}`);
      for (const tile of tiles) {
        assert.ok(
          tile.minX >= left - EPSILON,
          `${phase}: tile exceeds the left row envelope`,
        );
        assert.ok(
          tile.maxX <= right + EPSILON,
          `${phase}: tile exceeds the right row envelope`,
        );
        assert.ok(
          Math.abs((tile.minY + tile.maxY) / 2 - (tile.placement?.y ?? 0)) <
            EPSILON,
          "only an added kan tile may move toward the center from the base row",
        );
      }
      if (exposed.length) {
        const gap =
          Math.min(...exposed.map((tile) => tile.minX)) -
          Math.max(...hand.map((tile) => tile.maxX));
        assert.ok(
          gap >= 0.5 - EPSILON,
          `${phase}: only ${gap} units separate the draw and meld`,
        );
      }
      if (phase === "after-draw") {
        const gap = hand.at(-1).minX - hand.at(-2).maxX;
        assert.ok(
          gap > 0.25 && gap < 0.75,
          "the draw must remain adjacent but visibly separated",
        );
      }
    }
  }
});

test("meld placement preserves every physical tile with added kans beside their called tiles", () => {
  for (const melds of MELD_ROWS) {
    const row = layoutPlayerRow(melds);
    assert.equal(
      row.melds.length,
      melds.reduce((sum, meld) => sum + meld.tiles.length, 0),
    );
    assertSeparatedTiles(meldFootprints(row, "south"), "one-row meld groups");
    for (const meld of melds) {
      const own = row.melds.filter((p) => p.meld === meld);
      assert.deepEqual(
        own.map((p) => p.index).sort(),
        meld.tiles.map((_, index) => index),
      );
      for (const placement of own)
        assert.equal(
          placement.sideways,
          placement.index === meld.calledIndex || placement.added,
        );
      const base = own.filter((placement) => !placement.added);
      for (let index = 1; index < base.length; index++)
        assert.ok(
          base[index].x > base[index - 1].x,
          "reversing meld groups must preserve the tile order inside each group",
        );
      const added = own.find((p) => p.added);
      if (meld.type === "KAKAN") {
        const called = own.find((p) => p.index === meld.calledIndex);
        assert.equal(added.x, called.x);
        assert.equal(added.index, meld.addedIndex);
        const gap = added.y - called.y - 1;
        assert.ok(
          gap > 0 && gap < 0.08,
          "the two sideways tiles need a narrow visible gap",
        );
      } else assert.equal(added, undefined);
      for (const placement of own)
        if (!placement.added) assert.equal(placement.y, 0);
    }
    for (let index = 1; index < melds.length; index++) {
      const previous = meldFootprints(
        { melds: row.melds.filter((p) => p.meld === melds[index - 1]) },
        "south",
      );
      const next = meldFootprints(
        { melds: row.melds.filter((p) => p.meld === melds[index]) },
        "south",
      );
      assert.ok(
        Math.max(...next.map((p) => p.maxX)) <
          Math.min(...previous.map((p) => p.minX)),
        "each newer meld must remain separately readable to the left",
      );
    }
  }
});

test("initial hands center their reserved draw slot independently of future meld widths", () => {
  const wideMelds = Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3));
  const rowWidths = [
    playerRowSpan([]),
    playerRowSpan(wideMelds),
    PLAYER_ROW_WIDTH,
  ];
  const initial = layoutPlayerRow([], rowWidths[0]);
  for (const rowWidth of rowWidths) {
    const row = layoutPlayerRow([], rowWidth);
    assert.equal(
      row.handLeft,
      initial.handLeft,
      "future meld space must not shift the initial hand",
    );
    const hand = handFootprints(row, 0, "south", true, "after-draw");
    const left = hand[0].minX,
      right = hand.at(-1).maxX;
    assert.ok(
      Math.abs((left + right) / 2 - PLAYER_ROW_CENTER) < EPSILON,
      "the thirteen tiles and reserved draw slot must be centered together",
    );
    assert.ok(left >= PLAYER_ROW_CENTER - rowWidth / 2 - EPSILON);
    assert.ok(right <= PLAYER_ROW_CENTER + rowWidth / 2 + EPSILON);
  }
});

test("appending one through four mixed melds leaves older groups fixed at the row's right edge", () => {
  const melds = Object.freeze([
    makeMeld("PON", 2),
    makeMeld("CHI", 0),
    makeMeld("ANKAN"),
    makeMeld("DAIMINKAN", 1),
  ]);
  const measuredWidth = playerRowSpan(melds);
  for (const rowWidth of [PLAYER_ROW_WIDTH, measuredWidth]) {
    const right = PLAYER_ROW_CENTER + rowWidth / 2;
    let previous = layoutPlayerRow([], rowWidth);
    for (let count = 1; count <= melds.length; count++) {
      const row = layoutPlayerRow(melds.slice(0, count), rowWidth);
      assert.deepEqual(
        row.melds.filter((placement) => placement.meld !== melds[count - 1]),
        previous.melds,
        "a newly called group must not move or rotate any older tile",
      );
      const bounds = meldFootprints(row, "south");
      assert.ok(
        Math.abs(Math.max(...bounds.map((tile) => tile.maxX)) - right) <
          EPSILON,
        "the oldest group must remain anchored at the fixed right edge",
      );
      if (count > 1) {
        const added = bounds.filter(
          (tile) => tile.placement.meld === melds[count - 1],
        );
        const older = bounds.filter(
          (tile) => tile.placement.meld !== melds[count - 1],
        );
        assert.ok(
          Math.max(...added.map((tile) => tile.maxX)) <
            Math.min(...older.map((tile) => tile.minX)),
          "the new group must occupy space to the left of every older group",
        );
      }
      previous = row;
    }
  }
});

test("upgrading a pon within multiple melds preserves every existing tile and the hand origin", () => {
  for (const calledIndex of [0, 1, 2]) {
    for (const ponIndex of [0, 1, 2, 3]) {
      const pon = makeMeld("PON", calledIndex);
      const kan = makeMeld("KAKAN", calledIndex);
      const melds = [makeMeld("CHI", 0), makeMeld("ANKAN"), makeMeld("PON", 1)];
      melds.splice(ponIndex, 0, pon);
      const upgraded = melds.map((meld) => (meld === pon ? kan : meld));
      for (const rowWidth of [PLAYER_ROW_WIDTH, playerRowSpan(melds)]) {
        const before = layoutPlayerRow(melds, rowWidth);
        const after = layoutPlayerRow(upgraded, rowWidth);
        assert.equal(
          after.handLeft,
          before.handLeft,
          "adding a kan tile moved the concealed hand",
        );
        assert.equal(
          after.width,
          before.width,
          "adding a kan tile widened the base row",
        );
        for (let groupIndex = 0; groupIndex < melds.length; groupIndex++) {
          const oldTiles = before.melds.filter(
            (tile) => tile.meld === melds[groupIndex],
          );
          const newTiles = after.melds.filter(
            (tile) => tile.meld === upgraded[groupIndex] && !tile.added,
          );
          assert.equal(newTiles.length, oldTiles.length);
          for (let tileIndex = 0; tileIndex < oldTiles.length; tileIndex++) {
            const oldTile = oldTiles[tileIndex],
              newTile = newTiles[tileIndex];
            assert.equal(
              newTile.index,
              oldTile.index,
              "a base tile changed its display order",
            );
            assert.equal(
              newTile.x,
              oldTile.x,
              "a base tile moved horizontally during added kan",
            );
            assert.equal(
              newTile.y,
              oldTile.y,
              "a base tile moved vertically during added kan",
            );
            assert.equal(
              newTile.sideways,
              oldTile.sideways,
              "added kan changed the original call direction",
            );
          }
        }
        const added = after.melds.find((tile) => tile.added);
        const called = after.melds.find(
          (tile) => tile.meld === kan && tile.index === calledIndex,
        );
        assert.equal(added.x, called.x);
        assert.ok(
          added.y > called.y,
          "the added tile must stay beside its original called tile",
        );
      }
    }
  }
});

/** 他家の席 seat に副露 melds の列を置いたときの、手牌（ツモ牌を含む）と副露の牌の足元。 */
function opponentFootprints(d, seat, melds, eastMelds, standing) {
  const placed = placeOpponentRow(
    melds,
    opponentRowSlot(seat, d.opponentSlots, d, eastMelds),
    d.opponentScale,
  );
  return [
    ...handFootprints(
      placed.row,
      melds.length,
      seat,
      standing,
      "after-draw",
      placed,
      d.opponentRadius,
    ),
    ...meldFootprints(placed.row, seat, placed, d.opponentRadius),
  ];
}

test("rows of neighboring seats share the far corners without touching, stay off every river and keep their near ends beyond the near river edge", () => {
  for (const mode of ["desktop", "portrait"])
    for (const riverRows of [3, 4]) {
      const d = tableDimensions(mode, riverRows),
        rivers = SEATS.flatMap((seat) => riverFootprints(seat, d)),
        label = `${mode}, ${riverRows} river rows`;
      for (const standing of [false, true]) {
        for (const melds of MELD_ROWS)
          for (const seat of ["west", "north", "east"]) {
            const tiles = opponentFootprints(d, seat, melds, melds, standing),
              row = `${label}, ${seat} row ${measurePlayerRowWidth(melds)}`;
            for (const tile of tiles) {
              for (const river of rivers)
                assert.equal(
                  boundsOverlap(tile, river),
                  false,
                  `${row}: a tile enters a river`,
                );
              // 手前の左右の角は自家の手牌が画面で覆うので、上家と下家の列は手前の基準の牌の河の外の端より手前へ出ない。
              assert.ok(
                tile.minY >= -d.tableRiverOuter - EPSILON,
                `${row}: a tile comes nearer than the near river edge`,
              );
            }
          }
        // 奥の左の角は上家の手牌と対面の副露、奥の右の角は対面の手牌と下家の副露が分ける。
        for (const a of MELD_ROWS)
          for (const b of MELD_ROWS) {
            const corners = [
              [
                opponentFootprints(d, "west", a, b, standing),
                opponentFootprints(d, "north", b, [], standing),
              ],
              [
                opponentFootprints(d, "north", a, b, standing),
                opponentFootprints(d, "east", b, b, standing),
              ],
            ];
            for (const [first, second] of corners)
              for (const tile of first)
                for (const other of second)
                  assert.equal(
                    boundsOverlap(tile, other),
                    false,
                    `${label}: rows ${measurePlayerRowWidth(a)} of ${tile.seat} and ${measurePlayerRowWidth(b)} of ${other.seat} touch in a corner`,
                  );
          }
      }
    }
});

test("the other players' tiles keep one width that fits four called melds into the range of every seat, and only a longer row with kans shrinks into its range", () => {
  for (const mode of ["desktop", "portrait"])
    for (const riverRows of [3, 4]) {
      const d = tableDimensions(mode, riverRows),
        s = d.opponentScale,
        label = `${mode}, ${riverRows} river rows`;
      assert.equal(d.riverRows, riverRows);
      assert.ok(s <= d.tableTile);
      // どの席の範囲にも副露 4 つの列がこの幅のまま入る。縦の画面で基準の牌より小さい幅は、いちばん狭い範囲にちょうど
      // 入る幅。横長の画面ではその幅より小さくして、範囲に牌 1 枚より広い余りを残す。
      const spans = Object.values(d.opponentSlots).map(
        (slot) => slot.right - slot.left,
      );
      assert.ok(Math.min(...spans) >= CALLED_ROW_WIDTH * s - EPSILON, label);
      if (mode === "desktop")
        assert.ok(Math.min(...spans) > (CALLED_ROW_WIDTH + 1) * s, label);
      else if (s < d.tableTile)
        assert.ok(Math.min(...spans) <= CALLED_ROW_WIDTH * s + 1e-6, label);
      // 上家の副露と下家の手牌は手前の基準の牌の河の外の端まで、上家の手牌と下家の副露は奥の角の隣の列の外の端まで。
      // 対面の列は、両隣の列の幅に入らない。
      const outer = d.opponentRadius + (2 / 3) * s,
        inner = d.opponentRadius - (2 / 3) * s,
        { west, north, east } = d.opponentSlots;
      assert.ok(Math.abs(west.right - d.tableRiverOuter) < EPSILON, label);
      assert.ok(Math.abs(east.left + d.tableRiverOuter) < EPSILON, label);
      assert.ok(Math.abs(west.left + outer) < EPSILON, label);
      assert.ok(Math.abs(east.right - outer) < EPSILON, label);
      assert.ok(north.right < inner && -north.left < inner, label);
      for (const seat of ["west", "north", "east"]) {
        const slot = d.opponentSlots[seat];
        for (const melds of MELD_ROWS) {
          const rowLength = measurePlayerRowWidth(melds),
            placed = placeOpponentRow(melds, slot, s),
            row = `${label}, ${seat} row ${rowLength}`;
          assert.ok(
            Math.abs(
              placed.scale - Math.min(s, (slot.right - slot.left) / rowLength),
            ) < EPSILON,
            `${row}: the tiles have another size`,
          );
          if (rowLength <= CALLED_ROW_WIDTH + EPSILON)
            assert.equal(placed.scale, s, `${row}: the tiles shrink`);
          const tiles = [
            ...handFootprints(
              placed.row,
              melds.length,
              "south",
              false,
              "after-draw",
              placed,
            ),
            ...meldFootprints(placed.row, "south", placed),
          ];
          for (const tile of tiles)
            assert.ok(
              tile.minX >= slot.left - EPSILON &&
                tile.maxX <= slot.right + EPSILON,
              `${row}: a tile leaves the range of the row`,
            );
          // 手牌と副露は間を詰めた 1 つの列で、副露 4 つの列が範囲の右の端で終わる所（席の左寄りの決まった所）から
          // 始まる。範囲からはみ出す分だけ内へずれる。
          const start = Math.max(
              slot.left,
              Math.min(
                slot.right - CALLED_ROW_WIDTH * s,
                (PLAYER_ROW_CENTER - measurePlayerRowWidth([]) / 2) * s,
              ),
            ),
            left = Math.min(
              Math.max(start / placed.scale, slot.left / placed.scale),
              slot.right / placed.scale - rowLength,
            );
          assert.ok(
            Math.abs(placed.row.handLeft - 0.5 - left) < EPSILON,
            `${row}: the hand does not start the compact row`,
          );
          if (melds.length)
            assert.ok(
              Math.abs(
                Math.max(...tiles.map((tile) => tile.maxX)) -
                  (left + rowLength) * placed.scale,
              ) < EPSILON,
              `${row}: the first meld does not end the compact row`,
            );
        }
      }
    }
  // 河の 4 段目は、河の外の端を 1 段ぶんだけ外へ出す。他家の列の置き場所（横長の画面では、牌を縮める前の幅の列）と
  // 河の間は変わらない。
  for (const mode of ["desktop", "portrait"]) {
    const three = tableDimensions(mode, 3),
      four = tableDimensions(mode, 4),
      share = mode === "desktop" ? DESKTOP_OPPONENT_SHARE : 1;
    const beyondRiver = (d) =>
      d.opponentRadius -
      (ADDED_KAN_REACH * d.opponentScale) / share -
      d.riverOuter;
    assert.ok(
      Math.abs(four.riverOuter - three.riverOuter - three.pitchY) < EPSILON,
      `${mode}: the fourth row moves the river edge by another distance`,
    );
    assert.ok(
      Math.abs(beyondRiver(four) - beyondRiver(three)) < EPSILON,
      `${mode}: the fourth row changes the space between the river and the rows`,
    );
  }
});

test("on the desktop table the added tile of an added kan stays a gap away from the outer edge of the river and a row without melds stays further away", () => {
  for (const riverRows of [3, 4]) {
    const d = tableDimensions("desktop", riverRows);
    const inner = (reach) => d.opponentRadius - reach * d.opponentScale;
    assert.ok(inner(ADDED_KAN_REACH) - d.riverOuter >= 0.35 - EPSILON);
    assert.ok(inner(2 / 3) - d.riverOuter >= 1.35 - EPSILON);
  }
});

test("river tiles are smaller than the table tile and end where a river of table tiles would end, leaving room around the centre display, and landscape tables shrink the centre display and the rivers together about the centre while the rows keep their place", () => {
  for (const mode of ["desktop", "portrait"])
    for (const riverRows of [3, 4]) {
      const d = tableDimensions(mode, riverRows),
        portrait = tableDimensions("portrait", riverRows),
        label = `${mode}, ${riverRows} river rows`;
      assert.ok(d.riverWidth < d.tableTile, label);
      assert.ok(
        Math.abs(
          d.riverRadius +
            (riverRows - 1) * d.pitchY +
            (2 / 3) * d.riverWidth -
            d.riverOuter,
        ) < EPSILON,
        `${label}: the river does not end at its outer edge`,
      );
      // 縦の画面の河の外の端は、基準の牌で 3 段並べた河（中央の表示から 0.3 離す）の外の端。その分、1 段目と中央の
      // 表示の間が空く。他家の列は、どの画面でもその外に置く。
      const tableRiver =
        portrait.centerWidth / 2 +
        0.3 +
        (4 / 3) * d.tableTile +
        2 * (portrait.pitchY * (d.tableTile / portrait.riverWidth));
      assert.ok(
        Math.abs(d.tableRiverOuter - (riverRows - 3) * d.pitchY - tableRiver) <
          EPSILON,
        `${label}: the rows moved`,
      );
      // 横長の画面では、中央の表示と河を、縦の画面の形から卓の真ん中を中心に縮める。
      const shrink =
        mode === "desktop"
          ? DESKTOP_RIVER_SHARE / (portrait.riverWidth / d.tableTile)
          : 1;
      assert.ok(shrink <= 1, label);
      assert.ok(
        Math.abs(d.riverWidth - portrait.riverWidth * shrink) < EPSILON &&
          Math.abs(d.centerWidth - portrait.centerWidth * shrink) < EPSILON &&
          Math.abs(d.riverRadius - portrait.riverRadius * shrink) < EPSILON,
        `${label}: the centre display and the rivers do not shrink together`,
      );
      assert.ok(
        Math.abs(
          d.riverOuter -
            (riverRows - 3) * d.pitchY -
            (portrait.riverOuter - (riverRows - 3) * portrait.pitchY) * shrink,
        ) < EPSILON,
        `${label}: the river moved its outer edge`,
      );
      assert.ok(
        d.riverRadius - (2 / 3) * d.riverWidth - d.centerWidth / 2 >
          0.3 * shrink,
        `${label}: the river crowds the centre display`,
      );
    }
});

test("a river keeps three rows until its nineteenth tile opens a fourth", () => {
  assert.deepEqual(
    [0, 1, 18, 19, 24, 25].map(riverRowCount),
    [3, 3, 3, 4, 4, 5],
  );
});

test("three players leave the opposite seat empty and have no 2m to 8m", () => {
  assert.deepEqual(displaySeats(4), [0, 1, 2, 3]);
  assert.deepEqual(displaySeats(3), [0, 1, null, 2]);
  assert.equal(tileCopies("5m", 3), 0);
  assert.equal(tileCopies("5mr", 3), 0);
  assert.equal(tileCopies("9m", 3), 4);
  assert.equal(tileCopies("5pr", 3), 1);
  assert.equal(tileCopies("5m"), 3);
});

test("only real melds shorten the hand: a pon moves the centred hand by one and a half tiles", () => {
  const open = layoutPlayerRow([meld("PON", ["P", "P", "P"])]);
  assert.equal(open.melds.length, 3);
  assert.ok(
    Math.abs(open.handLeft - layoutPlayerRow([]).handLeft - 1.5 * 1.012) < 1e-9,
  );
  assert.ok(
    measurePlayerRowWidth([meld("PON", ["P", "P", "P"])]) >
      measurePlayerRowWidth([]),
  );
});
