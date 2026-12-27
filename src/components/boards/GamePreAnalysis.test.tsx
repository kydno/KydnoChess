import { parseUci } from "chessops";
import { atom, createStore, Provider } from "jotai";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { beforeEach, expect, test, vi } from "vitest";
import type { Score } from "@/bindings";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { activeTabAtom } from "@/state/atoms";
import { engineDefaultsAtom } from "@/state/engineDefaults";
import {
  analysedByFamily,
  engineBestFamily,
  preAnalysisRequestedFamily,
  preAnalysisRunningFamily,
} from "@/state/preAnalysis";
import { createTreeStore } from "@/state/store/tree";
import { mainlineNodes } from "@/utils/recentGames";
import GamePreAnalysis from "./GamePreAnalysis";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const mocks = vi.hoisted(() => ({
  listeners: new Set<(e: { payload: unknown }) => void>(),
  getBestMoves: vi.fn(),
  engine: (id: string) => ({ type: "local", id, name: id, path: `/${id}`, settings: [] }),
}));

vi.mock("@/bindings", async (original) => ({
  ...(await original<typeof import("@/bindings")>()),
  commands: { getBestMoves: mocks.getBestMoves, killEngines: vi.fn() },
  events: {
    bestMovesPayload: {
      listen: (cb: (e: { payload: unknown }) => void) => {
        mocks.listeners.add(cb);
        return Promise.resolve(() => mocks.listeners.delete(cb));
      },
    },
  },
}));

// The real one reads engines.json through the backend.
vi.mock("@/state/atoms", async (original) => ({
  ...(await original<typeof import("@/state/atoms")>()),
  enginesAtom: atom([mocks.engine("bar"), mocks.engine("review")]),
}));

const cp = (value: number): Score => ({ value: { type: "cp", value }, wdl: null });
const IN_GAME = cp(999);
const REVIEW = cp(25);

beforeEach(() => {
  mocks.listeners.clear();
  mocks.getBestMoves.mockReset();
  mocks.getBestMoves.mockImplementation((_id, _path, tab, _go, { fen, moves }) => {
    const payload = {
      tab,
      fen,
      moves,
      progress: 100,
      bestLines: [{ score: REVIEW, uciMoves: ["a2a3"] }],
    };
    setTimeout(() => {
      for (const cb of [...mocks.listeners]) cb({ payload });
    });
    return Promise.resolve({ status: "ok", data: null });
  });
});

test("evals left over from the game are all redone by the analysis engine", async () => {
  const tree = createTreeStore();
  for (const uci of ["f2f3", "e7e5", "g2g4", "b8c6"]) {
    tree.getState().appendMove({ payload: parseUci(uci)! });
  }
  tree.getState().setResult("0-1");
  const plies = mainlineNodes(tree.getState().root).length;
  for (let ply = 0; ply < plies; ply++) {
    tree.getState().setScoreAt(Array(ply).fill(0), IN_GAME);
  }

  tree.getState().goToMove([0, 0]);

  const jotai = createStore();
  jotai.set(activeTabAtom, "t");
  jotai.set(engineDefaultsAtom, (d) => ({
    ...d,
    evalBar: { engineId: "bar", nodes: 10 },
    analysis: { engineId: "review", nodes: 5000 },
  }));
  jotai.set(preAnalysisRequestedFamily("t"), true);

  const root = createRoot(document.createElement("div"));
  await act(async () => {
    root.render(
      <Provider store={jotai}>
        <TreeStateContext.Provider value={tree}>
          <GamePreAnalysis />
        </TreeStateContext.Provider>
      </Provider>,
    );
  });
  await act(async () => {
    await vi.waitFor(() => {
      expect(Object.keys(jotai.get(engineBestFamily("t")))).toHaveLength(plies);
      expect(jotai.get(preAnalysisRunningFamily("t"))).toBe(false);
    });
  });

  expect(mainlineNodes(tree.getState().root).map((n) => n.score)).toEqual(
    Array(plies).fill(REVIEW),
  );
  // Looking at move 2 of 4: that one, the one before it, the rest, then the start.
  expect(mocks.getBestMoves.mock.calls.map((c) => c[4].moves.length)).toEqual([2, 1, 3, 4, 0]);
  for (const [id, , , go] of mocks.getBestMoves.mock.calls) {
    expect([id, go]).toEqual(["review", { t: "Nodes", c: 5000 }]);
  }
  expect(jotai.get(analysedByFamily("t"))?.engineId).toBe("review");
  await act(async () => root.unmount());
});
