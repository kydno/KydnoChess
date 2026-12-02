import { CheckIcon, Group, Text } from "@mantine/core";
import type { ComboboxItem, ComboboxLikeRenderOptionInput } from "@mantine/core";
import type { LocalEngine } from "@/utils/engines";
import { engineElo } from "@/utils/lc0Networks";

/**
 * `data` + `renderOption` for an engine `<Select>`: each row shows the engine name
 * with its Elo right-aligned at the end ("Maia 1100 ……… 1100 Elo"). Engines without
 * their own `elo` get one from the known Lc0 networks table (display only).
 */
export function engineSelectOptions(engines: LocalEngine[]) {
  const elos = new Map(engines.map((e) => [e.id, engineElo(e)]));
  return {
    data: engines.map((e) => ({ value: e.id, label: e.name })),
    // Narrow selects (Play's opponent picker) would otherwise truncate the names.
    comboboxProps: {
      position: "bottom-end" as const,
      styles: { dropdown: { minWidth: 260 } },
    },
    renderOption: ({ option, checked }: ComboboxLikeRenderOptionInput<ComboboxItem>) => {
      const elo = elos.get(option.value);
      return (
        <Group gap={8} wrap="nowrap" w="100%">
          {checked && <CheckIcon size={12} style={{ flexShrink: 0, opacity: 0.6 }} />}
          <Text fz="sm" flex={1} truncate>
            {option.label}
          </Text>
          {elo != null && (
            <Text fz="xs" c="dimmed" style={{ flexShrink: 0, fontVariantNumeric: "tabular-nums" }}>
              {elo} Elo
            </Text>
          )}
        </Group>
      );
    },
  };
}
