import { nukiTilePosition } from "../../src/features/replay/renderer/tileLayout.ts";
import { nukiTargets } from "../../src/features/replay/renderer/targets.ts";
import {
  local,
  tableDimensions,
} from "../../src/features/replay/renderer/projection.ts";
import * as THREE from "three";
import test from "node:test";
import assert from "node:assert/strict";

test("set-aside norths lie in the corner between the river and the next seat's river, apart from both", () => {
  for (const layout of ["portrait", "desktop", "landscape"]) {
    const d = tableDimensions(layout);
    const half = d.riverWidth / 2;
    const depth = (d.riverWidth * 2) / 3;
    const riverRight = d.riverStart + 5 * d.pitchX + half;
    // 下家（east）の河は、卓の座標で y が河の始まりの牌の手前の縁より奥にある。
    const nextRiverNear = local("east", d.riverStart - half, 0).y;
    const positions = [0, 1, 2, 3].map((index) => nukiTilePosition(index, d));
    assert.ok(positions[0].x - half > riverRight + d.riverWidth / 3, layout);
    for (const [index, { x, y }] of positions.entries()) {
      assert.equal(y, -d.riverRadius - 2 * d.pitchY, layout);
      if (index > 0)
        assert.ok(
          Math.abs(x - positions[index - 1].x - d.pitchX) < 1e-9,
          layout,
        );
      assert.ok(y + depth < nextRiverNear - d.riverWidth, layout);
      assert.ok(x + half < d.opponentRadius - depth, layout);
    }
  }
});

test("nuki targets cover all 3 seats in sanma (empty placeholder and multi-tile) and are empty in 4p", () => {
  const camera = new THREE.PerspectiveCamera(55, 16 / 9, 0.1, 160);
  camera.position.set(0, -18, 22);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  camera.updateProjectionMatrix();
  const dimensions = tableDimensions("desktop");

  const sanma = {
    players: [{ nuki: 0 }, { nuki: 2 }, { nuki: 1 }],
  };
  const targets = nukiTargets(sanma, dimensions, camera, 1280, 720, 0);
  assert.equal(targets.length, 3);
  assert.deepEqual(
    targets.map((target) => [target.seat, target.empty]),
    [
      [0, true],
      [1, false],
      [2, false],
    ],
  );
  for (const target of targets) {
    assert.equal(target.points.length, 4);
  }

  const yonma = {
    players: [{ nuki: 0 }, { nuki: 0 }, { nuki: 0 }, { nuki: 0 }],
  };
  assert.deepEqual(nukiTargets(yonma, dimensions, camera, 1280, 720, 0), []);
});
