import { MantineProvider } from "@mantine/core";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, test } from "vitest";
import type { PlayedElo } from "@/utils/playedElo";
import { defaultTree, type GameHeaders } from "@/utils/treeReducer";
import PlayedLikeRow, { playedEloContext } from "./PlayedLikeRow";

const elo = (value: number): PlayedElo => ({
  elo: value,
  low: value - 150,
  high: value + 150,
  scale: "chess.com",
});

function text(props: Parameters<typeof PlayedLikeRow>[0]) {
  const html = renderToStaticMarkup(
    <MantineProvider>
      <PlayedLikeRow {...props} />
    </MantineProvider>,
  );
  const div = document.createElement("div");
  div.innerHTML = html;
  for (const style of div.querySelectorAll("style")) style.remove();
  return div.textContent;
}

describe("PlayedLikeRow", () => {
  test("shows both estimates with their range and scale", () => {
    expect(text({ analysed: true, estimates: { white: elo(850), black: elo(600) } })).toBe(
      "Played likechess.com rating estimate850700–1000600450–750",
    );
  });

  test("doesn't blame the game while there is no model", () => {
    const none = { white: null, black: null };
    // Nor shows its numbers.
    const some = { white: elo(850), black: elo(600) };
    for (const estimates of [none, some]) {
      expect(text({ analysed: true, estimates, built: false })).toBe(
        "Played likeStill being built––",
      );
    }
  });

  test("says why there is no number", () => {
    expect(text({ analysed: false, estimates: null })).toBe("Played likeNeeds the full analysis––");
    expect(text({ analysed: true, estimates: { white: elo(850), black: null } })).toBe(
      "Played likechess.com rating estimate850700–1000–Too few moves",
    );
  });
});

describe("playedEloContext", () => {
  const headers = (h: Partial<GameHeaders>): GameHeaders => ({ ...defaultTree().headers, ...h });

  test("passes the time control on", () => {
    const h = headers({ time_control: "600" });
    expect(playedEloContext(h, { bookPlies: 4 }, "white")).toEqual({
      timeControl: "600",
      bookPlies: 4,
      engineBest: undefined,
    });
  });

  test("falls back to each side's own time control", () => {
    const played = headers({ white_time_control: "600", black_time_control: "60+1" });
    expect(playedEloContext(played, {}, "white").timeControl).toBe("600");
    expect(playedEloContext(played, {}, "black").timeControl).toBe("60+1");
    const reopened = headers({ other: { WhiteTimeControl: "600", BlackTimeControl: "60+1" } });
    expect(playedEloContext(reopened, {}, "black").timeControl).toBe("60+1");
  });
});
