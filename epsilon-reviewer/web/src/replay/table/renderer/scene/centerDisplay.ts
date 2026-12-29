import {
  CanvasTexture,
  Group,
  Mesh,
  MeshBasicMaterial,
  PlaneGeometry,
  SRGBColorSpace,
} from "three";
import { slottedSeats, windIndex } from "../../../document/seats.ts";
import {
  DISPLAY,
  DISPLAY_CASE,
  RIICHI_SLOT,
  SCORE_BOX,
  WIND_BOX,
  type DisplayBox,
} from "../geometry/centerDisplay.ts";
import { seatPoint } from "../geometry/seats.ts";
import type { TableFrame } from "../types.ts";
import type { TableMaterials } from "./materials.ts";
import type { Resources } from "./resources.ts";

const COLORS = {
  panel: "#414c59",
  panelEdge: "#8b969e",
  /** 風の印。手番の席は明るくする。 */
  wind: { plate: "#697784", text: "#e1e8ec" },
  activeWind: { plate: "#9dd7e8", text: "#112c40" },
  score: { plate: "#081322", text: "#f3d35e" },
  /** リーチ棒の置き場の溝。rim は手前の縁に当たる光、wall は奥の壁の陰、floor は底。 */
  groove: { rim: "#6f7b88", wall: "#222a34", floor: "#353f4b" },
  middle: { frame: "#222c39", edge: "#6e7b89", screen: "#071626" },
  round: "#87e7f4",
  remaining: "#9ab9c8",
} as const;
/** 溝の手前の縁の光の線の幅と、溝の口から見える奥の壁の幅（px）。 */
const GROOVE = { rim: 1.5, wall: 4 } as const;

/** 卓の中央の表示（点数・風・局・残り）。 */
export interface CenterDisplay {
  /** 表示と台。リーチ棒もこの子にする。 */
  readonly group: Group;
  readonly screen: Mesh;
  paint(
    frame: Pick<TableFrame, "snapshot" | "dealer" | "viewSeat" | "labels">,
  ): void;
}

export function createCenterDisplay(
  { keep, box }: Resources,
  { black, case: casing }: TableMaterials,
): CenterDisplay {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = DISPLAY.pixels;
  const context = canvas.getContext("2d")!,
    texture = keep(new CanvasTexture(canvas));
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 8;

  const base = box(
      {
        width: DISPLAY_CASE,
        height: DISPLAY_CASE,
        depth: 0.35,
        corner: 0.28,
        bevel: 0.075,
      },
      black,
    ),
    frame = box(
      { width: 5.5, height: 5.5, depth: 0.32, corner: 0.23, bevel: 0.055 },
      casing,
    ),
    screen = new Mesh(
      keep(new PlaneGeometry(DISPLAY.size, DISPLAY.size)),
      keep(new MeshBasicMaterial({ map: texture, toneMapped: false })),
    );
  base.position.z = 0.06;
  frame.position.z = 0.22;
  screen.position.z = DISPLAY.z;
  const group = new Group();
  group.add(base, frame, screen);

  return {
    group,
    screen,
    paint({ snapshot, dealer, viewSeat, labels }) {
      const { players, activeSeat, remaining } = snapshot;
      paintPanel(context);
      for (const { slot, seat } of slottedSeats(viewSeat, players.length)) {
        const { angle } = seatPoint(slot, 0, 0);
        context.save();
        context.translate(DISPLAY.pixels / 2, DISPLAY.pixels / 2);
        context.rotate(-angle);
        paintSeat(
          context,
          labels.winds[windIndex(seat, dealer, players.length)]!,
          players[seat]!.score,
          activeSeat === seat,
        );
        paintGroove(context, angle);
        context.restore();
      }
      paintMiddle(context, labels.round, remaining, labels.remaining);
      texture.needsUpdate = true;
    },
  };
}

function fill(
  context: CanvasRenderingContext2D,
  color: string,
  { x, y, width, height }: DisplayBox,
) {
  context.fillStyle = color;
  context.fillRect(x, y, width, height);
}

function paintPanel(context: CanvasRenderingContext2D) {
  const size = DISPLAY.pixels;
  fill(context, COLORS.panel, { x: 0, y: 0, width: size, height: size });
  context.strokeStyle = COLORS.panelEdge;
  context.lineWidth = 2;
  context.strokeRect(4, 4, size - 8, size - 8);
}

/** 席の風の印と点数。 */
function paintSeat(
  context: CanvasRenderingContext2D,
  wind: string,
  score: number,
  active: boolean,
) {
  const mark = active ? COLORS.activeWind : COLORS.wind;
  context.textAlign = "center";
  fill(context, mark.plate, WIND_BOX);
  context.fillStyle = mark.text;
  context.font = "bold 56px sans-serif";
  context.fillText(
    wind,
    WIND_BOX.x + WIND_BOX.width / 2,
    WIND_BOX.y + WIND_BOX.height / 2 + 19,
  );
  fill(context, COLORS.score.plate, SCORE_BOX);
  context.fillStyle = COLORS.score.text;
  context.font = "bold 76px monospace";
  context.fillText(String(score), 0, SCORE_BOX.y + SCORE_BOX.height - 10);
}

/**
 * リーチ棒の置き場の溝を、カメラから見下ろした形に描く。口を奥の壁の色で塗り、その中に底をカメラの側へずらして重ねる
 * ので、奥の縁に沿って壁が細く残る。手前の縁には、口より少し広い形をカメラの側へずらして下に敷き、光の線を出す。
 *
 * @param angle 席の向き（ラジアン）。描く座標はこの向きに回してある
 */
function paintGroove(context: CanvasRenderingContext2D, angle: number) {
  // 画面の上（カメラから遠い側）の向き。
  const far = {
    x: Math.round(Math.sin(angle)),
    y: -Math.round(Math.cos(angle)),
  };
  /** 溝の口の形を、カメラの側へ nearer ずらし、外へ grow 広げて塗る。 */
  const groove = (color: string, nearer: number, grow: number) => {
    const { x, y, width, height, corner } = RIICHI_SLOT;
    context.fillStyle = color;
    context.beginPath();
    context.roundRect(
      x - far.x * nearer - grow,
      y - far.y * nearer - grow,
      width + 2 * grow,
      height + 2 * grow,
      corner + grow,
    );
    context.fill();
  };
  groove(COLORS.groove.rim, GROOVE.rim, GROOVE.rim);
  groove(COLORS.groove.wall, 0, 0);
  context.save();
  context.clip();
  groove(COLORS.groove.floor, GROOVE.wall, 0);
  context.restore();
}

/** 真ん中の、局の名前と残りの牌の数。 */
function paintMiddle(
  context: CanvasRenderingContext2D,
  round: string,
  remaining: number,
  remainingLabel: string,
) {
  const middle = DISPLAY.pixels / 2,
    frame = { x: 185, y: 185, width: 398, height: 398 };
  fill(context, COLORS.middle.frame, frame);
  context.strokeStyle = COLORS.middle.edge;
  context.lineWidth = 5;
  context.strokeRect(frame.x, frame.y, frame.width, frame.height);
  fill(context, COLORS.middle.screen, {
    x: 224,
    y: 224,
    width: 320,
    height: 320,
  });
  context.textAlign = "center";
  context.fillStyle = COLORS.round;
  context.font = "bold 64px sans-serif";
  context.fillText(round, middle, 320);
  context.font = "bold 112px monospace";
  context.fillText(String(remaining), middle, 442);
  context.fillStyle = COLORS.remaining;
  context.font = "36px sans-serif";
  context.fillText(remainingLabel, middle, 495);
}
