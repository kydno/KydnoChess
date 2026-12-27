import { Box, Divider, Group, SimpleGrid, Text } from "@mantine/core";
import { IconPuzzle } from "@tabler/icons-react";
import { useTranslation } from "react-i18next";
import type { PuzzleDatabaseInfo } from "@/bindings";
import { formatBytes, formatNumber } from "@/utils/format";
import GenericCard from "../common/GenericCard";
import { puzzleSetName } from "./usePuzzleSets";

/**
 * Files page: the installed puzzle sets as cards above the files, next to the
 * database cards. Click one to see its details; double-click to practice it.
 */
export default function FilesPuzzleSetCards({
  sets,
  search,
  selectedPath,
  onSelect,
  onPractice,
}: {
  sets: PuzzleDatabaseInfo[];
  search: string;
  selectedPath: string | null;
  onSelect: (path: string) => void;
  onPractice: (set: PuzzleDatabaseInfo) => void;
}) {
  const { t } = useTranslation();

  const q = search.trim().toLowerCase();
  const shown = sets.filter((set) => puzzleSetName(set).toLowerCase().includes(q));
  if (shown.length === 0) return null;

  return (
    <>
      <Text size="xs" fw={700} c="dimmed" tt="uppercase" px="sm" pt="sm">
        Puzzle sets
      </Text>
      <SimpleGrid cols={{ base: 1, md: 2 }} spacing="sm" p="xs">
        {shown.map((set) => (
          <GenericCard
            key={set.path}
            id={set.path}
            isSelected={selectedPath === set.path}
            setSelected={onSelect}
            onDoubleClick={() => onPractice(set)}
            Header={
              <Group wrap="nowrap" miw={0}>
                <IconPuzzle size="1.5rem" style={{ flexShrink: 0 }} />
                <Box miw={0}>
                  <Text fw={500} fz="sm" style={{ overflowWrap: "anywhere" }}>
                    {puzzleSetName(set)}
                  </Text>
                </Box>
              </Group>
            }
            stats={[
              { label: t("Puzzle.Puzzles"), value: formatNumber(set.puzzleCount) },
              { label: t("Databases.Card.Storage"), value: formatBytes(set.storageSize) },
            ]}
          />
        ))}
      </SimpleGrid>
      <Divider />
    </>
  );
}
