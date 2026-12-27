import { MantineProvider } from "@mantine/core";
import { parseUci } from "chessops";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { beforeEach, expect, test, vi } from "vitest";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
window.matchMedia ??= (() => ({
  matches: false,
  addEventListener: () => {},
  removeEventListener: () => {},
})) as never;
Object.defineProperty(document, "fonts", {
  value: { addEventListener: () => {}, removeEventListener: () => {} },
});
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
} as never;

vi.mock("@tanstack/react-router", () => ({ useNavigate: () => () => {} }));
vi.mock("./GameReview", () => ({ ClassBadge: () => null }));
vi.mock("./useReviewExtras", () => ({ useReviewExtras: () => ({}) }));
vi.mock("@/utils/explainContext", () => ({
  SYSTEM_PROMPT: "",
  moveNumber: () => "2.",
  buildExplainRequest: async () => ({
    focus: { label: "2. Nf3", cls: null, path: [0, 0, 0] },
    message: "CONTEXT",
  }),
}));
vi.mock("@/utils/llm", () => ({
  streamChat: async ({ onText }: { onText: (t: string) => void }) => {
    onText("It attacks ");
    onText("the pawn.");
  },
}));

beforeEach(() => localStorage.clear());

/** The app as after opening it: fresh modules, only the browser's storage is left. */
async function openApp(tab: string, moves: string[]) {
  vi.resetModules();
  const { createStore, Provider } = await import("jotai");
  const { atom } = await import("jotai");
  vi.doMock("@/state/atoms", async (original) => ({
    ...(await original<typeof import("@/state/atoms")>()),
    enginesAtom: atom([]),
  }));
  const { TreeStateContext } = await import("@/components/common/TreeStateContext");
  const { createTreeStore } = await import("@/state/store/tree");
  const { activeTabAtom } = await import("@/state/atoms");
  const { llmSettingsAtom } = await import("@/state/llm");
  const { default: ExplainPanel } = await import("./ExplainPanel");
  const jotai = createStore();
  jotai.set(activeTabAtom, tab);
  jotai.set(llmSettingsAtom, { apiKey: "sk-test", model: "test-model", effort: "default" });
  const tree = createTreeStore();
  for (const uci of moves) tree.getState().appendMove({ payload: parseUci(uci)! });
  tree.getState().goToMove([0, 0, 0]);
  const div = document.createElement("div");
  const root = createRoot(div);
  await act(async () =>
    root.render(
      <MantineProvider>
        <Provider store={jotai}>
          <TreeStateContext.Provider value={tree}>
            <ExplainPanel />
          </TreeStateContext.Provider>
        </Provider>
      </MantineProvider>,
    ),
  );
  const click = (find: (b: HTMLButtonElement) => boolean) =>
    act(async () => [...div.querySelectorAll("button")].find(find)!.click());
  return { div, click, close: () => act(async () => root.unmount()) };
}

test("an answer is still there after reloading, in another tab, until it's deleted", async () => {
  const game = ["e2e4", "e7e5", "g1f3", "b8c6"];
  const first = await openApp("one", game);
  await first.click((b) => b.textContent === "Explain why");
  await vi.waitFor(() => expect(first.div.textContent).toContain("It attacks the pawn."));
  await first.close();

  const other = await openApp("two", ["d2d4", "d7d5", "g1f3"]);
  expect(other.div.textContent).not.toContain("It attacks the pawn.");
  await other.close();

  const again = await openApp("two", game);
  expect(again.div.textContent).toContain("It attacks the pawn.");
  expect(again.div.textContent).toContain("test-model");
  expect(again.div.textContent).not.toContain("CONTEXT");
  await again.click((b) => b.ariaLabel === "Delete this explanation");
  expect(again.div.textContent).not.toContain("It attacks the pawn.");
  await again.close();

  const last = await openApp("three", game);
  expect(last.div.textContent).not.toContain("It attacks the pawn.");
  await last.close();
});
