import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  displaySeats,
  SEAT_SLOTS,
  seatAt,
} from "../../src/features/replay/model/seats.ts";
import { FRAMINGS } from "../../src/features/replay/table/renderer/framing.ts";
import {
  createHandLights,
  createTableLights,
} from "../../src/features/replay/table/renderer/lights.ts";
import {
  local,
  screenBounds,
  tableDimensions,
} from "../../src/features/replay/table/renderer/projection.ts";
import { createResources } from "../../src/features/replay/table/renderer/resources.ts";
import {
  CENTER_CANVAS_SIZE,
  CENTER_DISPLAY_SIZE,
  CENTER_DISPLAY_Z,
  RIICHI_SLOT,
  RIICHI_STICK,
  SCORE_BOX,
  WIND_BOX,
} from "../../src/features/replay/table/renderer/tableMetrics.ts";
import {
  CALLED_ROW_WIDTH,
  concealedTileX,
  layoutPlayerRow,
  measurePlayerRowWidth,
  nukiTilePosition,
  opponentRowSlot,
  ownHandLeft,
  placeOpponentRow,
  placeOwnMelds,
  PLAYER_ROW_CENTER,
  PLAYER_ROW_WIDTH,
  playerRowSpan,
  RIVER_FRAME,
} from "../../src/features/replay/table/renderer/tileLayout.ts";
import { discard } from "./fixtures.mjs";
import {
  buildFrame,
  EPSILON,
  formOf,
  LONG_RIVER,
  makeMeld,
  makeProjectionSnapshot,
  makeTileProjectionFixture,
  MELD_ROWS,
  SCREEN_SIZES,
  SEATS,
} from "./table-fixtures.mjs";

test("rivers carry the riichi marker past called tiles without changing replay data", () => {
  const plain = discard("3s");
  const riichi = discard("4s", { riichi: true });
  const calledRiichi = discard("4s", { riichi: true, called: true });
  const calledDiscard = discard("3s", { called: true });
  const cases = [
    { name: "ordinary river", river: [plain, plain], sideways: -1 },
    { name: "declaration", river: [plain, riichi, plain], sideways: 1 },
    { name: "called declaration", river: [plain, calledRiichi], sideways: -1 },
    {
      name: "next discard",
      river: [plain, calledRiichi, plain, plain],
      sideways: 1,
    },
    {
      name: "successive calls",
      river: [calledDiscard, plain, calledRiichi, calledDiscard, plain, plain],
      sideways: 1,
    },
    {
      name: "end of row",
      river: [...Array(5).fill(plain), calledRiichi, plain, plain],
      sideways: 5,
    },
    {
      name: "start of next row",
      river: [...Array(6).fill(plain), calledRiichi, plain, plain],
      sideways: 6,
    },
    { name: "rewind before riichi", river: [plain, plain], sideways: -1 },
  ];
  const fixture = makeTileProjectionFixture();
  try {
    for (const mode of ["desktop", "portrait"]) {
      const dimensions = tableDimensions(mode);
      for (const scenario of cases) {
        const river = Object.freeze(scenario.river);
        const snapshot = makeProjectionSnapshot([[], [], [], []], -1);
        for (const player of snapshot.players) player.river = river;
        fixture.layer.update({
          snapshot,
          event: { eventType: "dahai", actor: 0 },
          viewSeat: 0,
          reveal: true,
          form: formOf(mode),
          animateDraw: false,
        });
        for (const seat of SEATS) {
          const tiles = fixture.table.pieces.children.filter(
            (group) =>
              group.isGroup &&
              group.userData.kind === "river" &&
              group.userData.seat === seat,
          );
          const context = `${mode}: ${seat}: ${scenario.name}`;
          const baseAngle = local(seat, 0, 0).angle;
          assert.equal(
            tiles.length,
            river.filter((tile) => !tile.called).length,
            context,
          );
          for (const [index, tile] of tiles.entries()) {
            const sideways = index === scenario.sideways;
            assert.ok(
              Math.abs(
                tile.rotation.z - baseAngle - (sideways ? Math.PI / 2 : 0),
              ) < EPSILON,
              `${context}: discard ${index} has the wrong orientation`,
            );
            if (index % 6 === 0) continue;
            const previousWidth = index - 1 === scenario.sideways ? 4 / 3 : 1;
            const width = sideways ? 4 / 3 : 1;
            assert.ok(
              tile.position.distanceTo(tiles[index - 1].position) >=
                (dimensions.riverWidth * (previousWidth + width)) / 2 - EPSILON,
              `${context}: discard ${index} overlaps the previous tile`,
            );
          }
        }
      }
    }
  } finally {
    fixture.dispose();
  }
});

/** 卓の上の点 p を、席 seat から見た座標（x は右、y は奥）に直す。 */
function seatView(seat, p) {
  const angle = local(seat, 0, 0).angle;
  return {
    x: p.x * Math.cos(angle) + p.y * Math.sin(angle),
    y: p.y * Math.cos(angle) - p.x * Math.sin(angle),
  };
}

test("the third river row takes every tile from the thirteenth on: the nineteenth and twentieth tiles lie at the seventh and eighth places of the third row, a riichi tile in the third row moves the later tiles of that row by a third of a tile, and a riichi tile in an earlier row leaves the third row in place", () => {
  const plain = discard("3s"),
    riichi = discard("4s", { riichi: true });
  const fixture = makeTileProjectionFixture();
  try {
    for (const mode of ["desktop", "portrait"]) {
      const d = tableDimensions(mode),
        w = d.riverWidth;
      for (const sideways of [-1, 7, 12, 14, 19]) {
        const river = Object.freeze(
          Array.from({ length: 20 }, (_, index) =>
            index === sideways ? riichi : plain,
          ),
        );
        const snapshot = makeProjectionSnapshot([[], [], [], []], -1);
        for (const player of snapshot.players) player.river = river;
        fixture.layer.update({
          snapshot,
          event: { eventType: "dahai", actor: 0 },
          viewSeat: 0,
          reveal: true,
          form: formOf(mode),
          animateDraw: false,
        });
        // 横向きの牌が置かれた段（どの段にも無ければ -1）。
        const turnedRow =
          sideways < 0 ? -1 : Math.min(Math.floor(sideways / 6), 2);
        for (const seat of SEATS) {
          const label = `${mode}: ${seat}: riichi tile ${sideways}`;
          const tiles = fixture.table.pieces.children
            .filter(
              (group) =>
                group.isGroup &&
                group.userData.kind === "river" &&
                group.userData.seat === seat,
            )
            .map((group) => seatView(seat, group.position));
          assert.equal(tiles.length, 20, label);
          for (const [index, { x, y }] of tiles.entries()) {
            // 1 段目と 2 段目は 6 枚ずつ、13 枚目から後は 3 段目。横向きの牌はその牌の幅の 1/6、同じ段の後の牌は 1/3 だけ
            // 右へずれる。
            const row = Math.min(Math.floor(index / 6), 2),
              column = index - 6 * row,
              shift =
                index === sideways
                  ? w / 6
                  : row === turnedRow && index > sideways
                    ? w / 3
                    : 0;
            assert.ok(
              Math.abs(x - d.riverStart - column * d.pitchX - shift) <
                EPSILON &&
                Math.abs(y + d.riverRadius + row * d.pitchY) < EPSILON,
              `${label}: discard ${index} is not at place ${column} of row ${row}`,
            );
          }
          // 19 枚目と 20 枚目は、3 段目の 1 枚目（13 枚目）から 6 枚・7 枚分右の、3 段目の 7 枚目と 8 枚目。
          if (turnedRow !== 2)
            for (const [index, place] of [
              [18, 6],
              [19, 7],
            ])
              assert.ok(
                Math.abs(tiles[index].x - tiles[12].x - place * d.pitchX) <
                  EPSILON && Math.abs(tiles[index].y - tiles[12].y) < EPSILON,
                `${label}: discard ${index} is not at place ${place} of the third row`,
              );
        }
      }
    }
  } finally {
    fixture.dispose();
  }
});

test("initial tile positions along every seat start at the seat's usual left start across record widths, viewpoint, draws and reveal settings", () => {
  const wideMelds = Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3));
  const rowWidths = [
    playerRowSpan([]),
    playerRowSpan(wideMelds),
    PLAYER_ROW_WIDTH,
  ];
  for (const rowWidth of rowWidths) {
    const fixture = makeTileProjectionFixture(rowWidth);
    try {
      for (const mode of ["desktop", "portrait"])
        for (let viewSeat = 0; viewSeat < 4; viewSeat++)
          for (const drawnSeat of [-1, 0, 1, 2, 3])
            for (const reveal of [false, true]) {
              buildFrame(
                fixture,
                mode,
                [[], [], [], []],
                viewSeat,
                drawnSeat,
                reveal,
                false,
              );
              for (const [relativeSeat, seat] of SEATS.entries()) {
                const parent =
                  relativeSeat === 0
                    ? fixture.table.handGroup
                    : fixture.table.pieces;
                const hand = parent.children.filter(
                  (group) =>
                    group.isGroup &&
                    group.userData.kind === "hand" &&
                    group.userData.seat === seat,
                );
                const hasDraw = (viewSeat + relativeSeat) % 4 === drawnSeat;
                assert.equal(hand.length, 13 + Number(hasDraw));
                const axis = local(seat, 1, 0);
                // 自家の手牌は列を置く幅の左の端から、他家の手牌は席の範囲の左寄りの決まった所から並べる。
                const d = tableDimensions(mode),
                  handLeft =
                    relativeSeat === 0
                      ? ownHandLeft(rowWidth)
                      : placeOpponentRow(
                          [],
                          opponentRowSlot(seat, d.opponentSlots, d, []),
                          d.opponentScale,
                        ).row.handLeft;
                for (const [index, group] of hand.entries()) {
                  // 卓の半径とカメラは、牌の列の幅（牌譜ごとに違う）に合わせて変わってよい。
                  const alongSeat =
                    (group.position.x * axis.x + group.position.y * axis.y) /
                    group.scale.x;
                  const expected = concealedTileX(
                    index,
                    index === 13,
                    handLeft,
                  );
                  assert.ok(
                    Math.abs(alongSeat - expected) < EPSILON,
                    `${mode}, row ${rowWidth}, view ${viewSeat}, ${seat}: an initial tile shifted along its seat`,
                  );
                }
              }
            }
    } finally {
      fixture.dispose();
    }
  }
});

test("the viewed player's melds leave the hand row for their places in the table's near right corner, and the other players' melds share their row's scale with only added kans extending inward", () => {
  const fixture = makeTileProjectionFixture();
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      fixture.fit(width, height, mode, sidebar);
      for (const melds of MELD_ROWS) {
        buildFrame(
          fixture,
          mode,
          Array.from({ length: 4 }, () => melds),
          0,
          0,
          true,
          false,
        );
        const front = fixture.table.handGroup.children.filter((g) => g.isGroup);
        const hand = front.filter((g) => g.userData.kind === "hand");
        assert.equal(hand.length, 14 - 3 * melds.length);
        assert.equal(front.length, hand.length, "the hand row holds no meld");
        const tableTiles = fixture.table.pieces.children.filter(
          (g) => g.isGroup,
        );
        const exposed = tableTiles.filter(
          (g) => g.userData.seat === "south" && g.userData.kind === "meld",
        );
        assert.equal(
          exposed.length,
          melds.reduce((sum, meld) => sum + meld.tiles.length, 0),
        );
        // 自家の副露は、卓のカメラで見る卓の上の、角の決まった所に置く。
        const own = placeOwnMelds(
          melds,
          tableDimensions(mode),
          fixture.anchors().handLine,
          PLAYER_ROW_WIDTH,
        );
        for (const [index, group] of exposed.entries()) {
          assert.equal(group.userData.foreground, false);
          assert.deepEqual(group.scale.toArray(), [
            own.scale,
            own.scale,
            own.scale,
          ]);
          assert.equal(group.position.x, own.melds[index].x);
          assert.equal(group.position.y, own.melds[index].y);
        }
        const placements = layoutPlayerRow(melds).melds;
        for (const seat of ["east", "north", "west"]) {
          const row = tableTiles.filter(
            (g) => g.userData.seat === seat && g.userData.kind !== "river",
          );
          const dimensions = tableDimensions(mode),
            { scale } = placeOpponentRow(
              melds,
              opponentRowSlot(
                seat,
                dimensions.opponentSlots,
                dimensions,
                melds,
              ),
              dimensions.opponentScale,
            );
          let meldIndex = 0;
          for (const group of row) {
            assert.deepEqual(group.scale.toArray(), [scale, scale, scale]);
            const placement =
              group.userData.kind === "meld" ? placements[meldIndex++] : null;
            const radial =
              seat === "north" ? group.position.y : Math.abs(group.position.x);
            const expected =
              dimensions.opponentRadius - (placement?.y ?? 0) * scale;
            assert.ok(
              Math.abs(radial - expected) < EPSILON,
              "only added kans may move inward from the concealed and called tile row",
            );
          }
        }
      }
    }
  } finally {
    fixture.dispose();
  }
});

test("every other player's row keeps the opponent tile width up to four called melds, sits in one compact row from the seat's left start and only a longer row with kans shrinks into its range", () => {
  const kans = Array.from({ length: 4 }, () => makeMeld("DAIMINKAN", 3)),
    pons = Array.from({ length: 4 }, () => makeMeld("PON", 0));
  const cases = [
    [[], [makeMeld("PON", 2)], kans, []],
    [[], pons, pons.slice(0, 3), pons],
    [[], kans, [], kans],
  ];
  const fixture = makeTileProjectionFixture(playerRowSpan(kans));
  try {
    for (const meldsBySeat of cases)
      for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
        fixture.fit(width, height, mode, sidebar);
        buildFrame(fixture, mode, meldsBySeat, 0, 2, true, false);
        const d = tableDimensions(mode);
        for (const [relativeSeat, seat] of SEATS.entries()) {
          if (relativeSeat === 0) continue;
          const melds = meldsBySeat[relativeSeat],
            slot = opponentRowSlot(seat, d.opponentSlots, d, meldsBySeat[1]),
            rowLength = measurePlayerRowWidth(melds),
            label = `${mode} ${width}x${height}, ${seat} with ${melds.length} melds`;
          // 副露 4 つの列までは、どの席も他家の牌の幅のまま。槓で長くなった列だけ、範囲に収まるまで縮める。
          const scale = Math.min(
            d.opponentScale,
            (slot.right - slot.left) / rowLength,
          );
          if (rowLength <= CALLED_ROW_WIDTH + EPSILON)
            assert.ok(
              Math.abs(scale - d.opponentScale) < EPSILON,
              `${label}: a row of up to four called melds shrinks`,
            );
          const axis = local(seat, 1, 0);
          const row = fixture.table.pieces.children.filter(
            (g) =>
              g.isGroup &&
              g.userData.seat === seat &&
              (g.userData.kind === "hand" || g.userData.kind === "meld"),
          );
          assert.equal(
            row.length,
            13 -
              3 * melds.length +
              Number(relativeSeat === 2) +
              melds.reduce((n, m) => n + m.tiles.length, 0),
          );
          let right = -Infinity;
          for (const group of row) {
            assert.ok(
              Math.abs(group.scale.x - scale) < EPSILON,
              `${label}: a tile of the row has another size`,
            );
            const along = group.position.x * axis.x + group.position.y * axis.y,
              sideways =
                Math.abs(Math.sin(group.rotation.z - axis.angle)) > 0.5,
              reach = ((sideways ? 4 / 3 : 1) * group.scale.x) / 2;
            assert.ok(
              along - reach >= slot.left - EPSILON &&
                along + reach <= slot.right + EPSILON,
              `${label}: a tile leaves the range of the row`,
            );
            right = Math.max(right, along + reach);
          }
          // 手牌と副露を詰めた列は、副露 4 つの列が範囲の右の端で終わる所から始まり、範囲からはみ出す分だけ内へずれる。
          const start = Math.max(
              slot.left,
              Math.min(
                slot.right - CALLED_ROW_WIDTH * d.opponentScale,
                (PLAYER_ROW_CENTER - measurePlayerRowWidth([]) / 2) *
                  d.opponentScale,
              ),
            ),
            end =
              (Math.min(
                Math.max(start / scale, slot.left / scale),
                slot.right / scale - rowLength,
              ) +
                rowLength) *
              scale;
          if (melds.length)
            assert.ok(
              Math.abs(right - end) < EPSILON,
              `${label}: the first meld ends at ${right.toFixed(3)}, not at ${end.toFixed(3)}`,
            );
        }
      }
  } finally {
    fixture.dispose();
  }
});

test("three players' tiles lie below, right and left of the table from every view, each seat's norths outside the river frame on its own right above the viewer's hand, and the opposite side has none", () => {
  const fixture = makeTileProjectionFixture();
  try {
    fixture.fit(1366, 768, "desktop");
    const d = tableDimensions("desktop"),
      frame = d.riverOuter + RIVER_FRAME.gap + RIVER_FRAME.width;
    for (const viewSeat of [0, 1, 2]) {
      // 画面の位置（下・右・上・左）ごとの席。見ている席から自家・下家・空き・上家。
      const seated = [viewSeat, (viewSeat + 1) % 3, null, (viewSeat + 2) % 3];
      const snapshot = makeProjectionSnapshot([[], [], []], -1);
      // 席ごとに河と抜いた北の枚数を変えて、どの席の牌かを見分ける。
      for (const [seat, player] of snapshot.players.entries()) {
        player.river = player.river.slice(0, seat + 1);
        player.nuki = seat + 2;
      }
      const built = fixture.layer.update({
        snapshot,
        event: { eventType: "dahai", actor: 0 },
        viewSeat,
        reveal: true,
        form: "modern",
        animateDraw: false,
      });
      const drawn = [
        ...fixture.table.pieces.children,
        ...fixture.table.handGroup.children,
      ].filter((group) => group.isGroup);
      const count = (slot, kind) =>
        drawn.filter(
          (group) =>
            group.userData.seat === slot && group.userData.kind === kind,
        ).length;
      for (const [position, seat] of seated.entries())
        assert.deepEqual(
          [
            count(SEAT_SLOTS[position], "river"),
            count(SEAT_SLOTS[position], "hand"),
          ],
          seat === null ? [0, 0] : [seat + 1, 13],
          `view ${viewSeat}, ${SEAT_SLOTS[position]}`,
        );
      for (const [position, seat] of seated.entries()) {
        const slot = SEAT_SLOTS[position],
          label = `view ${viewSeat}, ${slot}`,
          angle = local(slot, 0, 0).angle;
        // 北の中心を、その席から見た座標（x は右、y は奥）に直す。
        const norths = drawn
          .filter(
            (group) =>
              group.userData.seat === slot && group.userData.kind === "nuki",
          )
          .map(({ position: p }) => ({
            x: p.x * Math.cos(angle) + p.y * Math.sin(angle),
            y: p.y * Math.cos(angle) - p.x * Math.sin(angle),
          }));
        assert.equal(norths.length, seat === null ? 0 : seat + 2, label);
        if (seat === null) continue;
        // どの北も席の側の線より席に近く、1 枚目は右の線より右にあり、残りはその左に並ぶ。
        for (const { x, y } of norths) {
          assert.ok(y + (2 / 3) * d.riverWidth < -frame, label);
          assert.ok(x > 0, label);
        }
        assert.ok(
          Math.max(...norths.map(({ x }) => x)) - d.riverWidth / 2 > frame,
          label,
        );
      }
      // 北は卓のカメラを合わせる箱の外にあるので、どの横長の画面でも、画面の内で、手前の手牌の箱より上に映ることを見る。
      const northGroups = drawn.filter(
        (group) => group.userData.kind === "nuki",
      );
      for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
        if (mode !== "desktop") continue;
        fixture.fit(width, height, mode, sidebar);
        const handTop = screenBounds(
          [fixture.composition.handEnvelope],
          fixture.table.handCamera,
          width,
          height,
        ).y;
        for (const group of northGroups) {
          const box = screenBounds(
              [group],
              fixture.table.camera,
              width,
              height,
            ),
            label = `view ${viewSeat}, ${group.userData.seat}, ${width}x${height}${sidebar ? " sidebar" : ""}`;
          assert.ok(box.x >= 0 && box.x + box.w <= width, label);
          assert.ok(box.y >= 0 && box.y + box.h < handTop, label);
        }
      }
      fixture.fit(1366, 768, "desktop");
      // もしもで押す河の牌は、見ている席によらず席の番号で指す。
      assert.deepEqual(
        built.river.map((piece) => piece.seat).sort(),
        [0, 1, 1, 2, 2, 2],
      );
    }
  } finally {
    fixture.dispose();
  }
});

test("three players' norths never touch a river of up to twenty-two tiles: on portrait tables they follow the tiles of a third row longer than six, and on landscape tables they stay where they are, outside the river frame", () => {
  const plain = discard("3s"),
    riichi = discard("4s", { riichi: true });
  const fixture = makeTileProjectionFixture();
  try {
    for (const mode of ["portrait", "desktop"]) {
      const d = tableDimensions(mode),
        // 縦の画面の北は線の内で河から牌の幅の 1/3 は離れ、横長の画面の北は河との間に線を 2 本挟む。
        gap =
          mode === "portrait"
            ? d.riverWidth / 3
            : RIVER_FRAME.gap + RIVER_FRAME.width;
      for (let riverTiles = 13; riverTiles <= LONG_RIVER; riverTiles++)
        for (let nuki = 1; nuki <= 4; nuki++) {
          // 縦の画面の隅に収まるのは、3 段目の伸びた牌と北を合わせて 4 枚分まで。
          const longer = Math.max(0, riverTiles - 18);
          if (mode === "portrait" && longer + nuki > 4) continue;
          const label = `${mode}, ${riverTiles} river tiles, ${nuki} norths`;
          // 3 段目の 1 枚目を立直の宣言牌にして、3 段目の後の牌を右へずらす。
          const river = Object.freeze(
            Array.from({ length: riverTiles }, (_, index) =>
              index === 12 ? riichi : plain,
            ),
          );
          const snapshot = makeProjectionSnapshot([[], [], []], -1);
          for (const player of snapshot.players) {
            player.river = river;
            player.nuki = nuki;
          }
          fixture.layer.update({
            snapshot,
            event: { eventType: "dahai", actor: 0 },
            viewSeat: 0,
            reveal: true,
            form: formOf(mode),
            animateDraw: false,
          });
          const groups = fixture.table.pieces.children.filter(
            (group) => group.isGroup,
          );
          const of = (kind) =>
            groups
              .filter((group) => group.userData.kind === kind)
              .map((group) => ({
                seat: group.userData.seat,
                box: new THREE.Box3().setFromObject(group),
                at: seatView(group.userData.seat, group.position),
              }));
          const rivers = of("river"),
            norths = of("nuki");
          assert.equal(norths.length, 3 * nuki, label);
          // どの北も、どの席の河の牌からも gap は離れる。
          for (const north of norths)
            for (const tile of rivers)
              assert.equal(
                north.box
                  .clone()
                  .expandByScalar(gap / 2)
                  .intersectsBox(tile.box.clone().expandByScalar(gap / 2)),
                false,
                `${label}: a ${north.seat} north comes nearer than ${gap.toFixed(3)} to a ${tile.seat} river tile`,
              );
          for (const seat of ["south", "east", "west"]) {
            const own = norths.filter((north) => north.seat === seat),
              third = rivers.filter(
                (tile) =>
                  tile.seat === seat &&
                  Math.abs(tile.at.y + d.riverRadius + 2 * d.pitchY) < EPSILON,
              );
            if (mode === "portrait")
              // 縦の画面では、北は 3 段目と同じ奥行きで、3 段目の最後の牌より右にある。
              for (const north of own)
                assert.ok(
                  Math.abs(north.at.y - third[0].at.y) < EPSILON &&
                    north.at.x > Math.max(...third.map((tile) => tile.at.x)),
                  `${label}: a ${seat} north is not after the third row`,
                );
            // 横長の画面では、北は河の長さによらず同じ所にある。
            else
              for (const [index, north] of own.entries()) {
                const usual = nukiTilePosition(index, 0, d);
                assert.ok(
                  Math.abs(north.at.x - usual.x) < EPSILON &&
                    Math.abs(north.at.y - usual.y) < EPSILON,
                  `${label}: a ${seat} north moved with the river`,
                );
              }
          }
        }
    }
  } finally {
    fixture.dispose();
  }
});

test("only the seats whose player, last-discard mark or view changed are rebuilt", () => {
  const fixture = makeTileProjectionFixture();
  try {
    const snapshot = makeProjectionSnapshot([[], [], [], []], -1);
    const frame = {
      snapshot,
      event: { eventType: "dahai", actor: 1 },
      viewSeat: 0,
      reveal: true,
      form: "modern",
      animateDraw: false,
    };
    assert.equal(fixture.layer.update(frame).rebuilt, true);
    const groups = () =>
      Object.fromEntries(
        SEATS.map((seat) => [
          seat,
          [
            ...fixture.table.pieces.children,
            ...fixture.table.handGroup.children,
          ].filter((group) => group.isGroup && group.userData.seat === seat),
        ]),
      );
    const before = groups();
    assert.equal(fixture.layer.update(frame).rebuilt, false);
    // 席 2 だけツモ牌が増えた局面。印は席 1 のまま。
    const drawn = {
      ...snapshot,
      players: snapshot.players.map((entry, seat) =>
        seat === 2 ? { ...entry, draw: "2p" } : entry,
      ),
    };
    const next = fixture.layer.update({
      ...frame,
      snapshot: drawn,
      event: { eventType: "tsumo", actor: 2 },
      animateDraw: true,
    });
    const after = groups();
    assert.equal(next.rebuilt, true);
    assert.equal(after.south[0], before.south[0]);
    assert.equal(after.west[0], before.west[0]);
    assert.notEqual(after.north[0], before.north[0]);
    // 席 1 の最後の打牌の印が外れるので、席 1 も作り直す。
    assert.notEqual(after.east[0], before.east[0]);
    assert.equal(
      next.arrival,
      after.north.filter((group) => group.userData.kind === "hand").at(-1),
    );
    // 他家のツモ牌の下の卓面には、輪を置く。
    const rings = fixture.table.pieces.children.filter(
      (mesh) => mesh.geometry?.type === "RingGeometry",
    );
    assert.equal(rings.length, 1);
    assert.deepEqual(
      [rings[0].position.x, rings[0].position.y],
      [next.arrival.position.x, next.arrival.position.y],
    );
  } finally {
    fixture.dispose();
  }
});

test("the riichi slot of each seat lies between its score and the edge of the display, clear of the wind marks and the other slots", () => {
  // 置き場の枠と、点数欄・表示の縁の線・風の印・隣の席の置き場との間に空ける余白（canvas の px）。
  const margin = 10;
  // 表示の縁の線は、表示の端から 4 px 内側に引く。
  const edge = CENTER_CANVAS_SIZE / 2 - 4;
  const slotRight = RIICHI_SLOT.x + RIICHI_SLOT.width,
    slotBottom = RIICHI_SLOT.y + RIICHI_SLOT.height;
  assert.equal(RIICHI_SLOT.x + RIICHI_SLOT.width / 2, 0);
  assert.equal(SCORE_BOX.x + SCORE_BOX.width / 2, 0);
  assert.ok(RIICHI_SLOT.width < SCORE_BOX.width);
  assert.ok(RIICHI_SLOT.y >= SCORE_BOX.y + SCORE_BOX.height + margin);
  assert.ok(slotBottom <= edge - margin);
  // 席から見て左の角にはその席の風の印があり、右の角には右隣の席の風の印が 90° 回って来る。
  assert.ok(RIICHI_SLOT.x >= WIND_BOX.x + WIND_BOX.width + margin);
  assert.ok(slotRight <= WIND_BOX.y - margin);
  // 隣の席の置き場は 90° 回って、席から見た横の RIICHI_SLOT.y より外に来る。
  assert.ok(slotRight <= RIICHI_SLOT.y - margin);
  // 置き場は、両端が半円の細長い溝。
  assert.equal(RIICHI_SLOT.corner, RIICHI_SLOT.height / 2);
  // 棒は置き場の真ん中に置く。置き場をほぼ埋め、棒の角は両端の半円の内側に収まる。
  const ends = RIICHI_STICK.x - RIICHI_SLOT.x,
    sides = RIICHI_STICK.y - RIICHI_SLOT.y;
  assert.equal(slotRight - (RIICHI_STICK.x + RIICHI_STICK.width), ends);
  assert.equal(slotBottom - (RIICHI_STICK.y + RIICHI_STICK.height), sides);
  assert.ok(sides > 0 && sides < RIICHI_STICK.height / 4);
  assert.ok(
    Math.hypot(RIICHI_SLOT.corner - ends, RIICHI_STICK.height / 2) <
      RIICHI_SLOT.corner,
  );
  assert.ok(RIICHI_STICK.dot < RIICHI_STICK.height);
});

// 席から見た座標での、棒の置き場の枠の上下の辺と横の端。中央の表示の座標から卓の座標への倍率を渡す。
function stickSlot(scale) {
  const pixel = (CENTER_DISPLAY_SIZE / CENTER_CANVAS_SIZE) * scale;
  return {
    pixel,
    slotTop: RIICHI_SLOT.y * pixel,
    slotBottom: (RIICHI_SLOT.y + RIICHI_SLOT.height) * pixel,
    slotSide: (RIICHI_SLOT.width / 2) * pixel,
  };
}

// 卓の座標の点を、席から見た座標（表示の辺に沿う向き along と、表示の中心からその席の側への距離 out）に直す。
function seatFrame(seat, x, y) {
  const { angle } = local(seat, 0, 0);
  return {
    along: x * Math.cos(angle) + y * Math.sin(angle),
    out: x * Math.sin(angle) - y * Math.cos(angle),
  };
}

test("each riichi seat alone has a stick lying on the centre display in the middle of its slot", () => {
  const fixture = makeTileProjectionFixture();
  const center = fixture.table.centerGroup;
  const sticks = () =>
    center.children.filter((object) => object.userData.stick !== undefined);
  const box = (object) => new THREE.Box3().setFromObject(object);
  // 棒の輪郭は両端の半円を多角形で近似し、縁の丸めの分だけわずかに張り出すので、大きさは表示の 1 辺の 0.1% ほどの幅で比べる。
  const tolerance = 5e-3;
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      fixture.fit(width, height, mode, sidebar);
      const { pixel, slotTop, slotBottom, slotSide } = stickSlot(
        center.scale.x,
      );
      const length = RIICHI_STICK.width * pixel;
      const stickWidth = RIICHI_STICK.height * pixel;
      // 棒と置き場の縁の間に空ける余白。棒は置き場をほぼ埋める。
      const margin = 2 * pixel;
      // 棒は、上の面がカメラから遠い側へずれて見える分の半分だけ、カメラの側（卓の座標の y の負の側）に置く。
      const nearer =
        RIICHI_STICK.thickness /
        Math.tan((FRAMINGS[formOf(mode, sidebar)].elevation * Math.PI) / 180) /
        2;
      for (const seatCount of [3, 4])
        for (let riichi = 0; riichi < 1 << seatCount; riichi++)
          for (let viewSeat = 0; viewSeat < seatCount; viewSeat++) {
            const snapshot = makeProjectionSnapshot(
              Array.from({ length: seatCount }, () => []),
              -1,
            );
            // 河は 4 段目まで伸ばし、1 段目に横向きの宣言牌と、鳴かれた牌の次に曲げた牌を置く。
            const river = Array.from({ length: 24 }, (_, index) =>
              discard("3s", { riichi: index === 2, called: index === 2 }),
            );
            for (const [seat, player] of snapshot.players.entries()) {
              player.riichi = (riichi & (1 << seat)) !== 0;
              player.river = river;
            }
            fixture.layer.update({
              snapshot,
              event: { eventType: "dahai", actor: 0 },
              viewSeat,
              reveal: true,
              form: formOf(mode, sidebar),
              animateDraw: false,
            });
            center.updateMatrixWorld(true);
            const context = `${width}x${height} ${formOf(mode, sidebar)}, ${seatCount} seats, riichi ${riichi}, view ${viewSeat}`;
            const expected = displaySeats(seatCount).flatMap((offset, slot) =>
              offset !== null &&
              snapshot.players[seatAt(viewSeat, offset, seatCount)].riichi
                ? [SEAT_SLOTS[slot]]
                : [],
            );
            const placed = sticks();
            assert.deepEqual(
              placed.map((stick) => stick.userData.stick).sort(),
              [...expected].sort(),
              context,
            );
            // 卓面には棒を置かない。
            assert.ok(
              fixture.table.pieces.children.every(
                (object) => object.userData.stick === undefined,
              ),
              `${context}: a stick lies on the felt`,
            );
            const tiles = fixture.table.pieces.children.filter(
              (group) => group.isGroup && group.userData.kind === "river",
            );
            for (const stick of placed) {
              const bounds = box(stick);
              const corners = [
                [bounds.min.x, bounds.min.y],
                [bounds.max.x, bounds.max.y],
              ].map(([x, y]) => seatFrame(stick.userData.stick, x, y));
              const along = corners.map((corner) => corner.along);
              const out = corners.map((corner) => corner.out);
              const shift = seatFrame(stick.userData.stick, 0, -nearer);
              assert.ok(
                Math.abs(
                  Math.min(...along) + Math.max(...along) - 2 * shift.along,
                ) < tolerance,
                `${context}: the stick is not centred under its score`,
              );
              assert.ok(
                Math.abs(
                  Math.min(...out) +
                    Math.max(...out) -
                    (slotTop + slotBottom) -
                    2 * shift.out,
                ) < tolerance,
                `${context}: the stick is not in the middle of its slot`,
              );
              assert.ok(
                Math.abs(Math.max(...along) - Math.min(...along) - length) <
                  tolerance,
                `${context}: the stick is not parallel to its side of the display`,
              );
              assert.ok(
                Math.abs(Math.max(...out) - Math.min(...out) - stickWidth) <
                  tolerance,
                `${context}: the stick has the wrong width`,
              );
              assert.ok(
                Math.max(...along) < slotSide - margin,
                `${context}: the stick reaches the end of its slot`,
              );
              assert.ok(
                Math.min(...out) > slotTop + margin &&
                  Math.max(...out) < slotBottom - margin,
                `${context}: the stick touches the side of its slot`,
              );
              assert.ok(
                Math.abs(bounds.min.z - CENTER_DISPLAY_Z) < tolerance,
                `${context}: the stick does not lie on the display`,
              );
              for (const tile of tiles)
                assert.ok(
                  !bounds.intersectsBox(box(tile)),
                  `${context}: the stick overlaps a discard`,
                );
              for (const other of placed)
                assert.ok(
                  other === stick || !bounds.intersectsBox(box(other)),
                  `${context}: two sticks overlap`,
                );
            }
          }
    }
    // 次の局の局面に移ると、立直していない席の棒は残らない。
    fixture.layer.update({
      snapshot: makeProjectionSnapshot([[], [], [], []], -1),
      event: { eventType: "dahai", actor: 0 },
      viewSeat: 0,
      reveal: true,
      form: "modern",
      animateDraw: false,
    });
    assert.equal(sticks().length, 0);
  } finally {
    fixture.dispose();
  }
});

test("seen from the camera, each riichi stick stays inside its slot", () => {
  const fixture = makeTileProjectionFixture();
  const center = fixture.table.centerGroup;
  const corner = new THREE.Vector3();
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      fixture.fit(width, height, mode, sidebar);
      const camera = fixture.table.camera;
      camera.updateMatrixWorld(true);
      const eye = camera.getWorldPosition(new THREE.Vector3());
      const { pixel, slotTop, slotBottom, slotSide } = stickSlot(
        center.scale.x,
      );
      // 棒の厚みで、棒の上の面は表示の面の上ではカメラから遠い側へずれて見える。棒はそのずれの半分だけカメラの側に
      // 置いてあるので、見える棒は置き場のほぼ真ん中に収まる（遠近で、奥の席の棒ほどずれが少し大きい）。そのずれを
      // 含めて、置き場の縁との間に空ける余白。
      const margin = 1.5 * pixel;
      for (const seatCount of [3, 4]) {
        const snapshot = makeProjectionSnapshot(
          Array.from({ length: seatCount }, () => []),
          -1,
        );
        for (const player of snapshot.players) player.riichi = true;
        fixture.layer.update({
          snapshot,
          event: { eventType: "dahai", actor: 0 },
          viewSeat: 0,
          reveal: true,
          form: formOf(mode, sidebar),
          animateDraw: false,
        });
        center.updateMatrixWorld(true);
        const sticks = center.children.filter(
          (object) => object.userData.stick !== undefined,
        );
        assert.equal(sticks.length, seatCount);
        for (const stick of sticks) {
          const bounds = new THREE.Box3().setFromObject(stick);
          const context = `${width}x${height} ${formOf(mode, sidebar)}, ${seatCount} seats, ${stick.userData.stick} stick`;
          for (const x of [bounds.min.x, bounds.max.x])
            for (const y of [bounds.min.y, bounds.max.y])
              for (const z of [bounds.min.z, bounds.max.z]) {
                // カメラから棒の角を通る線が、表示の面に当たる点。
                corner.set(x, y, z);
                const reach = (eye.z - CENTER_DISPLAY_Z) / (eye.z - corner.z);
                const seen = seatFrame(
                  stick.userData.stick,
                  eye.x + (corner.x - eye.x) * reach,
                  eye.y + (corner.y - eye.y) * reach,
                );
                assert.ok(
                  seen.out > slotTop + margin && seen.out < slotBottom - margin,
                  `${context}: the stick is seen on the side of its slot`,
                );
                assert.ok(
                  Math.abs(seen.along) < slotSide - margin,
                  `${context}: the stick is seen on the end of its slot`,
                );
              }
        }
      }
    }
  } finally {
    fixture.dispose();
  }
});

test("the red dot of each riichi stick is seen from the camera past the discards and the other sticks", () => {
  const fixture = makeTileProjectionFixture();
  const center = fixture.table.centerGroup;
  const raycaster = new THREE.Raycaster();
  const target = new THREE.Vector3();
  try {
    for (const [width, height, mode, sidebar] of SCREEN_SIZES) {
      fixture.fit(width, height, mode, sidebar);
      const camera = fixture.table.camera;
      camera.updateMatrixWorld(true);
      const pixel = (CENTER_DISPLAY_SIZE / CENTER_CANVAS_SIZE) * center.scale.x;
      const top = CENTER_DISPLAY_Z + RIICHI_STICK.thickness;
      const radius = (RIICHI_STICK.dot / 2) * pixel;
      const middle = (RIICHI_STICK.y + RIICHI_STICK.height / 2) * pixel;
      // 棒は、上の面がカメラから遠い側へずれて見える分の半分だけ、カメラの側（卓の座標の y の負の側）に置く。
      const nearer =
        RIICHI_STICK.thickness /
        Math.tan((FRAMINGS[formOf(mode, sidebar)].elevation * Math.PI) / 180) /
        2;
      for (const seatCount of [3, 4]) {
        const snapshot = makeProjectionSnapshot(
          Array.from({ length: seatCount }, () => []),
          -1,
        );
        // 点の手前に来る河の牌は、横向きの宣言牌より奥行きが長い、立てて置いた牌にする。
        const river = Array.from({ length: 24 }, () => discard("3s"));
        for (const player of snapshot.players) {
          player.riichi = true;
          player.river = river;
        }
        fixture.layer.update({
          snapshot,
          event: { eventType: "dahai", actor: 0 },
          viewSeat: 0,
          reveal: true,
          form: formOf(mode, sidebar),
          animateDraw: false,
        });
        fixture.table.pieces.updateMatrixWorld(true);
        center.updateMatrixWorld(true);
        const sticks = center.children.filter(
          (object) => object.userData.stick !== undefined,
        );
        assert.equal(sticks.length, seatCount);
        // 点の中心と、表示の中心の側・外の側の縁の近くを見る。
        for (const stick of sticks)
          for (const side of [-0.9, 0, 0.9]) {
            const point = local(
              stick.userData.stick,
              0,
              -(middle + side * radius),
            );
            target.set(point.x, point.y - nearer, top);
            raycaster.set(
              camera.position,
              target.sub(camera.position).normalize(),
            );
            let owner = raycaster.intersectObjects(
              [...fixture.table.pieces.children, ...center.children],
              true,
            )[0]?.object;
            while (owner && owner.userData.stick === undefined)
              owner = owner.parent;
            assert.equal(
              owner,
              stick,
              `${width}x${height} ${formOf(mode, sidebar)}, ${seatCount} seats: the dot of the ${stick.userData.stick} stick is hidden at ${side}`,
            );
          }
      }
    }
  } finally {
    fixture.dispose();
  }
});

test("the table and the hand are lit evenly from the left and the right, the table's shadows fall short and straight toward the viewer and the hand's shadows cover its row", () => {
  const resources = createResources();
  try {
    const table = createTableLights(resources.keep),
      hand = createHandLights(resources.keep);
    for (const [name, lights] of [
      ["table", table],
      ["hand", hand],
    ]) {
      const directional = lights.filter((light) => light.isDirectionalLight);
      for (const light of directional) {
        assert.ok(
          directional.some(
            (other) =>
              other.position.x === -light.position.x &&
              other.position.y === light.position.y &&
              other.position.z === light.position.z &&
              other.intensity === light.intensity &&
              other.color.equals(light.color),
          ),
          `${name}: the light at ${light.position.toArray()} has no twin on the other side`,
        );
        if (light.castShadow)
          assert.equal(
            light.position.x,
            0,
            `${name}: the shadows lean to a side`,
          );
      }
      for (const light of lights.filter((light) => light.isHemisphereLight))
        assert.deepEqual(light.position.toArray(), [0, 0, 1]);
    }
    const [key] = table.filter((light) => light.castShadow),
      [front] = hand.filter((light) => light.castShadow);
    assert.ok(
      key.position.y > 0 && key.position.y < key.position.z,
      "the table's shadows must fall toward the viewer, shorter than the tile is tall",
    );
    assert.ok(
      front.position.y < 0 && front.position.z > 0,
      "the hand must be lit from the front and above",
    );
    // 手牌の光は x = 0 から原点を向くので、影を作る範囲の左右は卓の x と同じになる。
    assert.ok(
      front.shadow.camera.left <= PLAYER_ROW_CENTER - PLAYER_ROW_WIDTH / 2 &&
        front.shadow.camera.right >= PLAYER_ROW_CENTER + PLAYER_ROW_WIDTH / 2,
      "the hand's shadows must cover the row",
    );
  } finally {
    resources.dispose();
  }
});

test("the contact shadow of every meld tile lies under its tile, shifted toward the viewer only", () => {
  const fixture = makeTileProjectionFixture();
  try {
    const [width, height, mode, sidebar] = SCREEN_SIZES[0];
    fixture.fit(width, height, mode, sidebar);
    for (const melds of MELD_ROWS) {
      buildFrame(
        fixture,
        mode,
        Array.from({ length: 4 }, () => melds),
        0,
        0,
        true,
        false,
      );
      let seen = 0;
      for (const parent of [fixture.table.handGroup, fixture.table.pieces])
        for (const [index, group] of parent.children.entries()) {
          if (group.userData.kind !== "meld") continue;
          const contact = parent.children[index + 1];
          assert.ok(contact.isMesh, "a meld tile has no contact shadow");
          assert.equal(contact.position.x, group.position.x);
          assert.ok(contact.position.y < group.position.y);
          assert.ok(contact.position.z < group.position.z);
          assert.equal(contact.rotation.z, group.rotation.z);
          seen++;
        }
      assert.equal(
        seen,
        4 * melds.reduce((sum, meld) => sum + meld.tiles.length, 0),
      );
    }
  } finally {
    fixture.dispose();
  }
});
