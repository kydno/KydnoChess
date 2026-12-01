import { Group, NumberInput, Select, Slider, Stack } from "@mantine/core";
import { useAtom, useAtomValue, useSetAtom } from "jotai";
import { enginesAtom } from "@/state/atoms";
import {
  clampNodes,
  type EngineRole,
  engineDefaultsAtom,
  MAX_NODES,
  MIN_NODES,
} from "@/state/engineDefaults";
import type { LocalEngine } from "@/utils/engines";

// The slider works in log10 space (hundredths), so each step multiplies the node
// count instead of adding to it: 1 → 10 → 100 → … → 100M are evenly spaced.
const LOG_MIN = Math.log10(MIN_NODES) * 100;
const LOG_MAX = Math.log10(MAX_NODES) * 100;
const toSlider = (nodes: number) => Math.log10(clampNodes(nodes)) * 100;
const fromSlider = (v: number) => {
  const raw = 10 ** (v / 100);
  // Round to 2 significant figures so dragging lands on tidy numbers.
  if (raw < 10) return clampNodes(raw);
  const mag = 10 ** (Math.floor(Math.log10(raw)) - 1);
  return clampNodes(Math.round(raw / mag) * mag);
};

export function formatNodes(n: number): string {
  if (n >= 1_000_000) return `${+(n / 1_000_000).toFixed(n % 1_000_000 ? 1 : 0)}M`;
  if (n >= 1_000) return `${+(n / 1_000).toFixed(n % 1_000 ? 1 : 0)}k`;
  return `${n}`;
}

const MARKS = [1, 100, 10_000, 1_000_000, 100_000_000].map((n) => ({
  value: toSlider(n),
  label: formatNodes(n),
}));

export default function EngineDefaultControl({ role }: { role: EngineRole }) {
  const [defaults, setDefaults] = useAtom(engineDefaultsAtom);
  const engines = useAtomValue(enginesAtom);
  const setEngines = useSetAtom(enginesAtom);
  const localEngines = (engines ?? []).filter((e): e is LocalEngine => e.type === "local");
  const current = defaults[role];

  const update = (patch: Partial<typeof current>) =>
    setDefaults((prev) => ({ ...prev, [role]: { ...prev[role], ...patch } }));

  return (
    <Stack gap={6} w={340} style={{ flexShrink: 0 }}>
      <Select
        placeholder="No default"
        clearable
        data={localEngines.map((e) => ({ value: e.id, label: e.name }))}
        value={localEngines.some((e) => e.id === current.engineId) ? current.engineId : null}
        onChange={(engineId) => {
          update({ engineId });
          // The analysis panel only lists engines that are switched on.
          if (role === "analysis" && engineId) {
            setEngines(async (prev) =>
              (await prev).map((e) => (e.id === engineId ? { ...e, loaded: true } : e)),
            );
          }
        }}
      />
      <Group gap="sm" wrap="nowrap" align="flex-start" pb="md">
        <Slider
          flex={1}
          min={LOG_MIN}
          max={LOG_MAX}
          step={1}
          marks={MARKS}
          value={toSlider(current.nodes)}
          scale={fromSlider}
          label={(v) => `${v.toLocaleString()} nodes`}
          onChange={(v) => update({ nodes: fromSlider(v) })}
          aria-label="Nodes"
        />
        <NumberInput
          w={120}
          size="xs"
          min={MIN_NODES}
          max={MAX_NODES}
          thousandSeparator=","
          allowDecimal={false}
          allowNegative={false}
          rightSection={<span style={{ fontSize: 10, opacity: 0.6, paddingRight: 6 }}>nodes</span>}
          rightSectionWidth={44}
          value={current.nodes}
          onChange={(v) => {
            const n = typeof v === "number" ? v : Number.parseInt(String(v).replace(/,/g, ""), 10);
            if (Number.isFinite(n) && n >= MIN_NODES) update({ nodes: clampNodes(n) });
          }}
        />
      </Group>
    </Stack>
  );
}
