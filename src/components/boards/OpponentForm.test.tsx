import { MantineProvider } from "@mantine/core";
import { atom, createStore, Provider } from "jotai";
import { act, useState } from "react";
import { createRoot } from "react-dom/client";
import { beforeEach, expect, test, vi } from "vitest";
import { lastOpponentAtom } from "@/state/lastOpponent";
import type { LastOpponent } from "@/utils/lastOpponent";
import { OpponentForm, type OpponentSettings } from "./OpponentForm";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
window.matchMedia ??= (() => ({
  matches: false,
  addEventListener: () => {},
  removeEventListener: () => {},
})) as never;
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as never;

const mocks = vi.hoisted(() => ({
  engine: (id: string) => ({ type: "local", id, name: id, version: "1", path: `/${id}` }),
}));
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (key: string) => key }) }));
vi.mock("@/components/common/GoModeInput", () => ({ default: () => null }));
vi.mock("@/components/panels/analysis/EngineSettingsForm", () => ({ default: () => null }));
vi.mock("@/state/atoms", async (original) => ({
  ...(await original<typeof import("@/state/atoms")>()),
  enginesAtom: atom([mocks.engine("stockfish"), mocks.engine("lc0-maia-1100")]),
}));

beforeEach(() => localStorage.clear());

/** The settings after opening the form with `initial`, and choosing "Engine" if it's a human. */
async function choose(last: LastOpponent | null, initial: OpponentSettings) {
  const jotai = createStore();
  jotai.set(lastOpponentAtom, last);
  let current = initial;
  function Form() {
    const [opponent, setOpponent] = useState(initial);
    current = opponent;
    return (
      <OpponentForm
        sameTimeControl
        opponent={opponent}
        setOpponent={setOpponent}
        setOtherOpponent={() => {}}
      />
    );
  }
  const div = document.createElement("div");
  const root = createRoot(div);
  await act(async () =>
    root.render(
      <MantineProvider>
        <Provider store={jotai}>
          <Form />
        </Provider>
      </MantineProvider>,
    ),
  );
  if (initial.type === "human") {
    await act(async () => div.querySelector<HTMLInputElement>('input[value="engine"]')!.click());
  }
  await act(async () => root.unmount());
  return current.type === "engine" ? [current.engine?.id, current.go] : null;
}

const human: OpponentSettings = { type: "human", name: "Player" };
const maiaAt = (c: number): LastOpponent => ({ engineId: "lc0-maia-1100", go: { t: "Nodes", c } });

test("choosing an engine starts with the last one played, or the first one", async () => {
  expect(await choose(null, human)).toEqual(["stockfish", { t: "Nodes", c: 1_000_000 }]);
  expect(await choose(maiaAt(1), human)).toEqual(["lc0-maia-1100", { t: "Nodes", c: 1 }]);
});

test("an engine that was removed since is replaced", async () => {
  const removed: OpponentSettings = {
    type: "engine",
    engine: mocks.engine("gone") as never,
    go: { t: "Nodes", c: 5 },
  };
  expect((await choose(null, removed))?.[0]).toBe("stockfish");
});
