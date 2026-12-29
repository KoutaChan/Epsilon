// 卓の席の数（4 人か 3 人）と、画面での席の位置。

export const SEAT_SLOTS = ["south", "east", "north", "west"] as const;
export type SeatSlot = (typeof SEAT_SLOTS)[number];

/** 席の番号と、その席の画面での位置。 */
export interface SlottedSeat {
  readonly slot: SeatSlot;
  readonly seat: number;
}

const THREE_PLAYER_SLOTS = ["south", "east", "west"] as const;

/** 見ている席から反時計回りに、席とその画面での位置を並べる。三人打ちでは対面の位置が空く。 */
export function slottedSeats(
  viewSeat: number,
  seats: number,
): readonly SlottedSeat[] {
  return (seats === 3 ? THREE_PLAYER_SLOTS : SEAT_SLOTS).map(
    (slot, offset) => ({ slot, seat: (viewSeat + offset) % seats }),
  );
}

/** 席の自風。東から数えた順番（0..3）。 */
export function windIndex(seat: number, dealer: number, seats: number): number {
  return (seat - dealer + seats) % seats;
}

const FOUR_SEATS = [0, 1, 2, 3] as const;
const THREE_SEATS = [0, 1, null, 2] as const;

/**
 * 画面の位置（見ている席から反時計回りに自家・下家・対面・上家）ごとに、その位置の席が見ている席からいくつ目かを返す。
 * 三人打ちでは対面の位置を空ける（null にする）。
 */
export function displaySeats(seats: number): readonly (number | null)[] {
  return seats === 3 ? THREE_SEATS : FOUR_SEATS;
}

/** 基準の席から offset 席進んだ席番号。 */
export function seatAt(start: number, offset: number, seats: number): number {
  return (start + offset) % seats;
}

/** 起家または見ている席から数えた順番。 */
export function seatOffset(start: number, seat: number, seats: number): number {
  return (seat - start + seats) % seats;
}
