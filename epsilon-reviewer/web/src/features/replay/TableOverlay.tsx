import { BACK } from "../../components/tileAssets.ts";
import { Tile, tileName } from "../../components/Tile";
import { roundName, seatName, windName } from "../../language/format";
import { useLanguage } from "../../language/LanguageProvider";
import { CandidateList } from "./CandidateList";
import { displaySeats, SEAT_SLOTS, seatAt, seatOffset } from "./model/seats.ts";
import { usePlayerNames } from "./playerNames.tsx";
import type { Layout, TableTargets } from "./renderer/types.ts";
import { ScenarioControls } from "./ScenarioPanel";
import { ScenarioPick, ScenarioTargets } from "./ScenarioTargets";
import type { Scenario } from "./scenario/useScenario.ts";
import type { TableElements } from "./tableElements.ts";
import type { Playback } from "./usePlayback.ts";

/** 卓に重ねる DOM（ドラ表示・名札・候補欄・もしもの操作と当たり判定）と、画面の読み上げに使う文を出す。 */
export function TableOverlay({
  elements,
  playback,
  scenario,
  targets,
  layout,
  candidateColumn,
}: {
  elements: TableElements;
  playback: Playback;
  scenario: Scenario;
  targets: TableTargets | null;
  layout: Layout;
  /** PC の画面で、AI の候補欄を卓の左に重ねるか。 */
  candidateColumn: boolean;
}) {
  const { t, locale } = useLanguage();
  const names = usePlayerNames();
  const { round, seat, reveal, stage } = playback;
  // もしもの局面を出している間は、卓の上の文字もその局面に合わせる。
  const snapshot = scenario.display;
  const { candidates, comparison, editing } = scenario;
  const list = (tiles: readonly string[]) =>
    tiles.map((tile) => tileName(tile, t)).join(t("replay.listSeparator"));
  const sticks = [
    {
      kind: "kyotaku" as const,
      label: t("replay.kyotakuCount", { count: snapshot.kyotaku }),
      content: (
        <>
          <span className="em-point-stick is-riichi" aria-hidden="true" />
          <span aria-hidden="true">{t("replay.kyotaku")}</span>
          <strong aria-hidden="true">{snapshot.kyotaku}</strong>
        </>
      ),
    },
    {
      kind: "honba" as const,
      label: t("replay.honbaCount", { count: snapshot.honba }),
      content: (
        <>
          <span className="em-point-stick" aria-hidden="true" />
          <span aria-hidden="true">{t("replay.honba")}</span>
          <strong aria-hidden="true">{snapshot.honba}</strong>
        </>
      ),
    },
  ];
  return (
    <div className="em-table-surface" inert={stage !== "table"}>
      <section
        className="em-board"
        ref={elements.board}
        aria-label={t("replay.board", { round: roundName(round, t) })}
      >
        <div
          className="em-dora-hud"
          ref={elements.dora}
          aria-label={t("replay.dora")}
        >
          <div className="em-dora">
            {Array.from({ length: 5 }, (_, index) => {
              const tile = snapshot.dora[index] ?? BACK;
              return editing && index < snapshot.dora.length ? (
                <ScenarioPick
                  key={index}
                  scenario={scenario}
                  target={{ kind: "dora", index }}
                  className="em-scenario-dora"
                  label={t("scenario.targetValue", {
                    target: t("scenario.dora"),
                    value: tileName(tile, t),
                  })}
                >
                  <Tile tile={tile} />
                </ScenarioPick>
              ) : (
                <Tile key={index} tile={tile} />
              );
            })}
          </div>
          <span className="em-dora-count">
            {sticks.map(({ kind, label, content }) =>
              editing ? (
                <ScenarioPick
                  key={kind}
                  scenario={scenario}
                  target={{ kind }}
                  className="em-dora-stat"
                  label={label}
                >
                  {content}
                </ScenarioPick>
              ) : (
                <span key={kind} className="em-dora-stat" aria-label={label}>
                  {content}
                </span>
              ),
            )}
          </span>
        </div>
        {editing && targets && (
          <ScenarioTargets
            scenario={scenario}
            targets={targets}
            playback={playback}
          />
        )}
        {displaySeats(round.seats).map((offset, position) => {
          const slot = SEAT_SLOTS[position]!;
          // 三人打ちでも対面の名札は空のまま置いておく。描画が名札の位置を決めるときに使うため。
          if (offset === null)
            return (
              <div
                key={slot}
                ref={elements.labels[slot]}
                className="em-player-label"
                data-player-label={slot}
                hidden
              />
            );
          const player = snapshot.players[seatAt(seat, offset, round.seats)]!,
            name = names.name(player.name, player.seat),
            wind = windName(
              seatOffset(round.dealer, player.seat, round.seats),
              t,
              true,
            );
          return (
            <div
              key={slot}
              ref={elements.labels[slot]}
              className="em-player-label"
              data-player-label={slot}
              data-active={player.seat === snapshot.activeSeat}
              title={t("replay.playerTitle", {
                seat: seatName(player.seat, round, t),
                name,
                score: player.score.toLocaleString(locale),
              })}
            >
              <span className="em-player-wind">{wind}</span>
              <span className="em-player-name">{name}</span>
              {/* 立直は名札の上に「リーチ」と書き、名札の幅を変えない。名札は局面ごとに置き直さないため。 */}
              {player.riichi && (
                <span className="em-player-riichi">{t("mahjong.riichi")}</span>
              )}
            </div>
          );
        })}
        {(layout === "landscape" || candidateColumn) && (
          <section
            className="em-action-candidates"
            ref={elements.candidates}
            aria-label={t("replay.topCandidates")}
            hidden={candidates.length === 0}
            data-scenario={scenario.active ? scenario.listStatus : undefined}
          >
            {candidates.length > 0 && (
              <CandidateList
                candidates={candidates}
                comparison={comparison}
                onCall={scenario.branchTo}
                afterCall={
                  scenario.branch?.status === "done"
                    ? scenario.branch.call
                    : null
                }
                onLeave={scenario.leaveBranch}
              />
            )}
          </section>
        )}
        {scenario.active && layout !== "portrait" && (
          <ScenarioControls
            elements={elements}
            scenario={scenario}
            playback={playback}
          />
        )}
        <div className="em-sr-only">
          {snapshot.players.map((player) => {
            const name = names.name(player.name, player.seat),
              visible = reveal || player.seat === seat;
            return (
              <section
                key={player.seat}
                aria-label={t("replay.hand", { name })}
              >
                <p>
                  {t("replay.labelValue", {
                    label: t("replay.hand", { name }),
                    value: visible ? list(player.hand) : t("tile.back"),
                  })}
                </p>
                {player.draw && (
                  <p>
                    {t("replay.labelValue", {
                      label: t("replay.draw"),
                      value: visible
                        ? tileName(player.draw, t)
                        : t("tile.back"),
                    })}
                  </p>
                )}
                <p>
                  {t("replay.labelValue", {
                    label: t("replay.river", { name }),
                    value: list(
                      player.river
                        .filter((tile) => !tile.called)
                        .map((tile) => tile.tile),
                    ),
                  })}
                </p>
                <p>
                  {t("replay.labelValue", {
                    label: t("replay.melds", { name }),
                    value: player.melds
                      .map((meld) => list(meld.tiles))
                      .join(t("replay.meldSeparator")),
                  })}
                </p>
                {player.nuki > 0 && (
                  <p>
                    {t("replay.labelValue", {
                      label: t("replay.nuki", { name }),
                      value: list(Array<string>(player.nuki).fill("N")),
                    })}
                  </p>
                )}
              </section>
            );
          })}
        </div>
      </section>
    </div>
  );
}
