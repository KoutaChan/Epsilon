import { seatName, windName } from "../../../language/format";
import { useLanguage } from "../../../language/LanguageProvider";

/** 席の風を 1 文字で出す印。読み上げには席の名前（東家など）を使う。 */
export function SeatWind({
  seat,
  round,
}: {
  seat: number;
  round: { dealer: number; seats: number };
}) {
  const { t } = useLanguage();
  const wind = (seat - round.dealer + round.seats) % round.seats;
  return (
    <span
      className="em-seat-wind"
      role="img"
      aria-label={seatName(seat, round, t)}
    >
      {windName(wind, t, true)}
    </span>
  );
}
