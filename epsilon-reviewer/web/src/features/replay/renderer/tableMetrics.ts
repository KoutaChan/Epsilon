/** 卓面を原点とした牌の底の高さと、平置きの牌の厚み。 */
export const TILE_BASE_Z = 0.085;
export const TILE_DEPTH = 0.61;
export const LANDSCAPE_RIVER_SCALE = 1.4;
export const DESKTOP_REFERENCE_WIDTH = 1440;
/** デスクトップの画面で候補欄を縮め始める画面の高さ。候補欄は幅と高さのうち、比の小さい方に合わせて縮める。 */
export const DESKTOP_CANDIDATE_REFERENCE_HEIGHT = 760;
/** デスクトップの画面で、基準の大きさの候補欄の右端（table.css の left と width の和）。 */
export const DESKTOP_CANDIDATES_RIGHT = 204;
export const CENTER_CANVAS_SIZE = 768;
/** 卓面（布）の幅。 */
export const FELT_WIDTH = 28.05;
/** 中央表示の中心から測った点数欄（canvas の px）。 */
export const SCORE_BOX = { x: -177, y: 210, width: 354, height: 86 } as const;
