/** 画面での席の位置。見ている席が手前（south）で、反時計回りに下家・対面・上家と並ぶ。 */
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

/** 親から順に並べた席の番号。 */
export function seatsFromDealer(dealer: number, seats: number): number[] {
  return Array.from(
    { length: seats },
    (_, offset) => (dealer + offset) % seats,
  );
}
