import test from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  displaySeats,
  SEAT_SLOTS,
  seatAt,
} from "../../src/features/replay/model/seats.ts";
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
  opponentRowSlot,
  layoutOwnRow,
  placeOpponentRow,
  PLAYER_ROW_CENTER,
  PLAYER_ROW_WIDTH,
  playerRowSpan,
} from "../../src/features/replay/table/renderer/tileLayout.ts";
import {
  local,
  tableDimensions,
} from "../../src/features/replay/table/renderer/projection.ts";
import { discard, meld } from "./fixtures.mjs";
import {
  EPSILON,
  MELD_ROWS,
  SCREEN_SIZES,
  SEATS,
  buildFrame,
  formOf,
  makeMeld,
  makeProjectionSnapshot,
  makeTileProjectionFixture,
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
                      ? layoutOwnRow([], rowWidth).handLeft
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

test("viewed melds share the hand camera and scale with only added kans extending inward", () => {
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
        const exposed = front.filter((g) => g.userData.kind === "meld");
        assert.equal(hand.length, 14 - 3 * melds.length);
        assert.equal(
          exposed.length,
          melds.reduce((sum, meld) => sum + meld.tiles.length, 0),
        );
        const placements = layoutPlayerRow(melds).melds;
        for (const [index, group] of exposed.entries()) {
          assert.equal(group.userData.foreground, true);
          assert.equal(group.userData.seat, "south");
          assert.deepEqual(
            group.scale.toArray(),
            hand[0].scale.toArray(),
            "meld tiles must use the same physical scale as the hand",
          );
          assert.equal(
            group.position.y,
            hand[0].position.y + placements[index].y,
            "only the added tile may occupy the adjacent foreground row",
          );
        }
        const tableTiles = fixture.table.pieces.children.filter(
          (g) => g.isGroup,
        );
        assert.ok(
          tableTiles.every(
            (g) => g.userData.seat !== "south" || g.userData.kind === "river",
          ),
          "the viewed player must not retain a detached table meld row",
        );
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
  assert.ok(RIICHI_SLOT.y >= SCORE_BOX.y + SCORE_BOX.height + margin);
  assert.ok(slotBottom <= edge - margin);
  // 席から見て左の角にはその席の風の印があり、右の角には右隣の席の風の印が 90° 回って来る。
  assert.ok(RIICHI_SLOT.x >= WIND_BOX.x + WIND_BOX.width + margin);
  assert.ok(slotRight <= WIND_BOX.y - margin);
  // 隣の席の置き場は 90° 回って、席から見た横の RIICHI_SLOT.y より外に来る。
  assert.ok(slotRight <= RIICHI_SLOT.y - margin);
  // 棒は置き場の真ん中に置き、枠との間を空ける。
  const ends = RIICHI_STICK.x - RIICHI_SLOT.x,
    sides = RIICHI_STICK.y - RIICHI_SLOT.y;
  assert.equal(slotRight - (RIICHI_STICK.x + RIICHI_STICK.width), ends);
  assert.equal(slotBottom - (RIICHI_STICK.y + RIICHI_STICK.height), sides);
  assert.ok(ends >= margin && sides >= margin);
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
      // 棒と置き場の枠の間に空ける余白。
      const margin = 10 * pixel;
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
              assert.ok(
                Math.abs(Math.min(...along) + Math.max(...along)) < tolerance,
                `${context}: the stick is not centred under its score`,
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
      // 棒の厚みで、棒の上の面は表示の面の上ではカメラから遠い側へずれて見える。そのずれを含めて、枠との間に空ける余白。
      const margin = 4 * pixel;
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
            target.set(point.x, point.y, top);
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
