import { Badge, Button, Divider, Group, Stack, Text } from "@mantine/core";
import { IconPuzzle, IconTrash } from "@tabler/icons-react";
import { useTranslation } from "react-i18next";
import type { PuzzleDatabaseInfo } from "@/bindings";
import { formatBytes, formatNumber } from "@/utils/format";
import { puzzleSetName } from "./usePuzzleSets";

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <Stack gap={0} align="center">
      <Text tt="uppercase" c="dimmed" fw={700} size="xs">
        {label}
      </Text>
      <Text fw={700} size="lg">
        {value}
      </Text>
    </Stack>
  );
}

/** Files page, right side: the selected puzzle set and what you can do with it. */
export default function PuzzleSetCard({
  set,
  onPractice,
  onDelete,
}: {
  set: PuzzleDatabaseInfo;
  onPractice: () => void;
  onDelete: () => void;
}) {
  const { t } = useTranslation();

  return (
    <Stack h="100%">
      <Stack align="center" px="md">
        <Text ta="center" fz="xl" fw="bold" style={{ overflowWrap: "anywhere" }}>
          {puzzleSetName(set)}
        </Text>
        <Badge>Puzzle set</Badge>
      </Stack>
      <Divider />
      <Group grow px="md">
        <Stat label={t("Puzzle.Puzzles")} value={formatNumber(set.puzzleCount)} />
        <Stat label={t("Databases.Card.Storage")} value={formatBytes(set.storageSize)} />
      </Group>
      <Text size="xs" c="dimmed" ta="center" px="md" style={{ overflowWrap: "anywhere" }}>
        {set.path}
      </Text>
      <Group justify="center" px="md">
        <Button leftSection={<IconPuzzle size="1rem" />} onClick={onPractice}>
          Practice
        </Button>
        <Button
          variant="default"
          c="red"
          leftSection={<IconTrash size="1rem" />}
          onClick={onDelete}
        >
          {t("Common.Delete")}
        </Button>
      </Group>
    </Stack>
  );
}
