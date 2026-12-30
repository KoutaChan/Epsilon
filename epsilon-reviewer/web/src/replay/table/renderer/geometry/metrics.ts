// 牌と卓面の寸法。牌の長さは牌の幅が 1、高さは卓面が原点。

/** 牌の縦の長さ。 */
export const TILE_HEIGHT = 4 / 3;
/** 牌の厚み。 */
export const TILE_DEPTH = 0.61;
/** 卓に置いた牌の底の高さ。 */
export const TILE_BASE_Z = 0.085;
/** 牌面の字の板の幅と高さ。 */
export const TILE_GLYPH = { width: 0.9, height: 1.2 } as const;
/** 他家のツモ牌を、持ち上げてから置くときのいちばん高い所（牌の底からの高さ）。 */
export const DRAW_LIFT = 0.5;

/** 手前の手牌の牌を卓面から起こす角度（ラジアン）。牌面を、手牌を映すカメラへ向ける。 */
export const HAND_TILT = (68 * Math.PI) / 180;
/** 手前の手牌の牌の、牌面の下の辺が、牌を置いた点から手前へ出る長さと、牌の底から浮く高さ。 */
export const HAND_FACE = {
  reach:
    (TILE_HEIGHT / 2) * Math.cos(HAND_TILT) +
    (TILE_DEPTH / 2) * Math.sin(HAND_TILT),
  lift: TILE_DEPTH * Math.cos(HAND_TILT),
} as const;

/** 卓面（布）の 1 辺と、角の丸みの半径。卓面は、卓の中心に置く正方形。 */
export const FELT = { size: 28.05, corner: 0.4 } as const;
