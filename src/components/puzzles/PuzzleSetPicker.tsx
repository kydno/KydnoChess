import {
  ActionIcon,
  Checkbox,
  Divider,
  Group,
  InputBase,
  Popover,
  ScrollArea,
  Stack,
  Text,
  Tooltip,
  UnstyledButton,
} from "@mantine/core";
import { IconSelector, IconTrash } from "@tabler/icons-react";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { PuzzleDatabaseInfo } from "@/bindings";
import { formatNumber } from "@/utils/format";
import { puzzleSetName } from "@/utils/puzzleSets";

/** Checklist of puzzle sets, with the ways to add more at the bottom. */
function PuzzleSetPicker({
  sets,
  selected,
  onToggle,
  onDelete,
  onAddDataset,
  onAddFromGames,
}: {
  sets: PuzzleDatabaseInfo[];
  /** File paths of the ticked sets. */
  selected: string[];
  onToggle: (path: string, ticked: boolean) => void;
  onDelete: (set: PuzzleDatabaseInfo) => void;
  onAddDataset: () => void;
  onAddFromGames: () => void;
}) {
  const { t } = useTranslation();
  const [opened, setOpened] = useState(false);

  /** For actions that open a window of their own. */
  const closeAnd = (action: () => void) => () => {
    setOpened(false);
    action();
  };

  return (
    <Popover opened={opened} onChange={setOpened} width="target" position="bottom" shadow="md">
      <Popover.Target>
        <InputBase
          component="button"
          type="button"
          pointer
          flex={1}
          miw={0}
          rightSection={<IconSelector size="1rem" />}
          rightSectionPointerEvents="none"
          onClick={() => setOpened((o) => !o)}
          // The popover only handles Escape while the focus is inside it.
          onKeyDown={(event) => {
            if (event.key === "Escape") setOpened(false);
          }}
        >
          <Text size="sm" truncate c={selected.length === 0 ? "dimmed" : undefined}>
            {selected.map(puzzleSetName).join(" + ") || t("Puzzle.SelectDatabase")}
          </Text>
        </InputBase>
      </Popover.Target>
      <Popover.Dropdown p={0}>
        <ScrollArea.Autosize mah="14rem">
          <Stack gap={0} p="xs">
            {sets.map((set) => {
              const name = puzzleSetName(set.path);
              return (
                <Group key={set.path} gap="xs" wrap="nowrap" justify="space-between">
                  <Checkbox
                    flex={1}
                    miw={0}
                    py={6}
                    styles={{ body: { alignItems: "center" }, labelWrapper: { minWidth: 0 } }}
                    label={
                      <>
                        <Text size="sm" style={{ overflowWrap: "anywhere" }}>
                          {name}
                        </Text>
                        <Text size="xs" c="dimmed">
                          {formatNumber(set.puzzleCount)} {t("Puzzle.Puzzles").toLowerCase()}
                        </Text>
                      </>
                    }
                    checked={selected.includes(set.path)}
                    onChange={(event) => onToggle(set.path, event.currentTarget.checked)}
                  />
                  <Tooltip label={`Delete ${name}`}>
                    <ActionIcon
                      color="red"
                      aria-label={`Delete ${name}`}
                      onClick={closeAnd(() => onDelete(set))}
                    >
                      <IconTrash size="1rem" />
                    </ActionIcon>
                  </Tooltip>
                </Group>
              );
            })}
            {sets.length === 0 && (
              <Text size="sm" c="dimmed" ta="center" py="xs">
                No puzzle sets yet
              </Text>
            )}
          </Stack>
        </ScrollArea.Autosize>
        <Divider />
        <Group gap={0} wrap="nowrap" align="stretch">
          <UnstyledButton flex={1} miw={0} p="xs" ta="center" onClick={closeAnd(onAddDataset)}>
            <Text size="xs" fw={500} c="var(--mantine-primary-color-light-color)">
              + {t("Puzzle.AddDataset")}
            </Text>
          </UnstyledButton>
          <Divider orientation="vertical" />
          <UnstyledButton flex={1} miw={0} p="xs" ta="center" onClick={closeAnd(onAddFromGames)}>
            <Text size="xs" fw={500} c="var(--mantine-primary-color-light-color)">
              + {t("Puzzle.AddFromGames")}
            </Text>
          </UnstyledButton>
        </Group>
      </Popover.Dropdown>
    </Popover>
  );
}

export default PuzzleSetPicker;
