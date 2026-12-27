import { MantineProvider } from "@mantine/core";
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import PlayerSelect from "./PlayerSelect";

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
Element.prototype.scrollIntoView ??= () => {};

vi.mock("@/utils/db", () => ({ query_players: vi.fn() }));

let root: Root;
let picked: string[];

beforeEach(async () => {
  picked = ["Ann"];
  function Form() {
    const [value, setValue] = useState(picked);
    picked = value;
    return (
      <PlayerSelect
        file="games.duckdb"
        loading={false}
        common={["Ann", "Bob", "Cy"]}
        value={value}
        onChange={setValue}
      />
    );
  }
  const div = document.createElement("div");
  document.body.append(div);
  root = createRoot(div);
  await act(async () =>
    root.render(
      <MantineProvider env="test">
        <Form />
      </MantineProvider>,
    ),
  );
  await act(async () => document.querySelector("input")!.click());
});

afterEach(async () => {
  await act(async () => root.unmount());
  document.body.innerHTML = "";
});

const options = () => [...document.querySelectorAll<HTMLElement>("[role=option]")];

async function click(name: string, shiftKey: boolean) {
  const option = options().find((o) => o.textContent === name)!;
  await act(async () => {
    option.dispatchEvent(new MouseEvent("mousedown", { bubbles: true, shiftKey }));
    option.dispatchEvent(new MouseEvent("click", { bubbles: true, shiftKey }));
  });
}

test("Shift-click picks several players and keeps the list open", async () => {
  await click("Bob", true);
  await click("Cy", true);
  expect(picked).toEqual(["Ann", "Bob", "Cy"]);
  expect(options()).toHaveLength(4);
  await click("Ann", true);
  expect(picked).toEqual(["Bob", "Cy"]);
});

test("a click without Shift goes back to one player, or everyone", async () => {
  await click("Bob", true);
  await click("Cy", false);
  expect(picked).toEqual(["Cy"]);
  await act(async () => document.querySelector("input")!.click());
  await click("Everyone's games", false);
  expect(picked).toEqual([]);
});
