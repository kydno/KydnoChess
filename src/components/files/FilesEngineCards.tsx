import { Divider, SimpleGrid, Text } from "@mantine/core";
import { useAtomValue } from "jotai";
import { useTranslation } from "react-i18next";
import { enginesAtom } from "@/state/atoms";
import { EngineCard, searchEngines } from "../engines/EngineManager";

/** Files page: your engines as cards. Click one to see and change its settings. */
export default function FilesEngineCards({
  search,
  onSelect,
}: {
  search: string;
  onSelect: (index: number) => void;
}) {
  const { t } = useTranslation();
  const shown = searchEngines(useAtomValue(enginesAtom) ?? [], search);
  if (shown.length === 0) return null;

  return (
    <>
      <Text size="xs" fw={700} c="dimmed" tt="uppercase" px="sm" pt="sm">
        {t("Engines.Title")}
      </Text>
      <SimpleGrid cols={{ base: 1, md: 2 }} spacing="sm" p="xs">
        {shown.map(({ item, index }) => (
          <EngineCard
            key={item.id}
            engine={item}
            index={index}
            isSelected={false}
            onSelect={onSelect}
          />
        ))}
      </SimpleGrid>
      <Divider />
    </>
  );
}
