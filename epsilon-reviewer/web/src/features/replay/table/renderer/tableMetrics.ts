/** 卓面を原点とした牌の底の高さと、平置きの牌の厚み。 */
export const TILE_BASE_Z = 0.085;
export const TILE_DEPTH = 0.61;
/** 他家のツモ牌を、卓の上で持ち上げてから置くときのいちばん高い所（牌の底からの高さ）。 */
export const DRAW_LIFT = 0.5;
/** 牌面の字の板の幅と高さ（牌の幅が 1）。 */
export const TILE_GLYPH = { width: 0.9, height: 1.2 } as const;
/** 手前の手牌の牌を卓面から起こす角度（度）。牌面を、手牌を映すカメラへ向ける。 */
export const HAND_TILE_TILT = 68;
const handTilt = (HAND_TILE_TILT * Math.PI) / 180;
/** 手前の手牌の牌が、置いた点から手前へ出る長さ（牌の幅が 1）。起こした牌の、牌面の下の辺までの距離。 */
export const HAND_TILE_REACH =
  (2 / 3) * Math.cos(handTilt) + (TILE_DEPTH / 2) * Math.sin(handTilt);
/** 中央の表示の面の 1 辺と、卓面を原点とした面の高さ。 */
export const CENTER_DISPLAY_SIZE = 5.25;
export const CENTER_DISPLAY_Z = 0.557;
/** 卓の中央の表示を描く canvas の 1 辺（px）。 */
export const CENTER_CANVAS_SIZE = 768;
/** 卓面（布）の 1 辺と、角の丸みの半径。卓面は、卓の中心に置く正方形。 */
export const FELT_SIZE = 28.05;
export const FELT_CORNER = 0.4;
/** 中央表示の中心から測った点数欄（canvas の px）。 */
export const SCORE_BOX = { x: -177, y: 208, width: 354, height: 74 } as const;
/**
 * 中央表示の中心から測った、点数欄の左の席の風の印（canvas の px）。表示の角の対角線の上に置くので、右隣の席の
 * 風の印は、席から見て左右対称の所に来る。
 */
export const WIND_BOX = { x: -316, y: 241, width: 75, height: 75 } as const;
/**
 * リーチ棒の置き場。席ごとに、点数欄と表示の縁の間に描く、角を少し丸めた枠。x・y・width・height は中央表示の中心
 * から測った枠の四角、corner は角の丸みの半径（canvas の px）。左右の風の印の間いっぱいに取る。立直していない席の
 * 置き場は空のまま見せる。
 */
export const RIICHI_SLOT = {
  x: -224,
  y: 294,
  width: 448,
  height: 70,
  corner: 10,
} as const;
/**
 * リーチ棒（千点棒）。中央の表示の面の上の、立直した席の置き場の真ん中に、表示の辺と平行に置く。角を少し丸めた
 * 細長い板で、x・y・width・height は点数欄と同じく、中央表示の中心から測った棒の底の四角、corner は角の丸みの
 * 半径、dot は棒の上の真ん中に付ける赤い丸の点の直径（canvas の px）。thickness は棒の厚さで、卓の座標。
 */
export const RIICHI_STICK = {
  x: -208,
  y: 308,
  width: 416,
  height: 42,
  corner: 8,
  dot: 22,
  thickness: 0.08,
} as const;
