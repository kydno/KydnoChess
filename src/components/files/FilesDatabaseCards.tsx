import { Divider, SimpleGrid, Text } from "@mantine/core";
import { useNavigate } from "@tanstack/react-router";
import { useAtom } from "jotai";
import { useTranslation } from "react-i18next";
import useSWR from "swr";
import { storedReferenceDbAtom } from "@/state/atoms";
import { useActiveDatabaseViewStore } from "@/state/store/database";
import { getDatabases, type SuccessDatabaseInfo } from "@/utils/db";
import { DatabaseCard } from "../databases/DatabasesPage";

/**
 * Files page: your databases as cards above the files, like the old Databases
 * page. Click one to see its details (and add, export, delete…); double-click
 * to open it in the explorer.
 */
export default function FilesDatabaseCards({
  search,
  onSelect,
}: {
  search: string;
  onSelect: (file: string) => void;
}) {
  const { t } = useTranslation();
  const { data: databases } = useSWR("databases", () => getDatabases());
  const [referenceDatabase, setReferenceDatabase] = useAtom(storedReferenceDbAtom);
  const showOnlySource = useActiveDatabaseViewStore((store) => store.showOnlySource);
  const navigate = useNavigate();

  const q = search.trim().toLowerCase();
  const shown = (databases ?? []).filter(
    (db) =>
      !q ||
      [db.filename, db.type !== "error" ? db.title : db.error].some((v) =>
        v.toLowerCase().includes(q),
      ),
  );
  if (shown.length === 0) return null;

  function openInExplorer(db: SuccessDatabaseInfo) {
    showOnlySource(
      db.file,
      (databases ?? []).filter((d) => d.type === "success").map((d) => d.file),
    );
    void navigate({ to: "/databases" });
  }

  return (
    <>
      <Text size="xs" fw={700} c="dimmed" tt="uppercase" px="sm" pt="sm">
        {t("Databases.Title")}
      </Text>
      <SimpleGrid cols={{ base: 1, md: 2 }} spacing="sm" p="xs">
        {shown.map((item) => (
          <DatabaseCard
            key={item.filename}
            item={item}
            isSelected={false}
            onSelect={onSelect}
            onOpen={openInExplorer}
            referenceDatabase={referenceDatabase}
            onToggleReference={(db) => {
              if (db.type !== "success") return;
              setReferenceDatabase((current) => (current === db.file ? null : db.file));
            }}
          />
        ))}
      </SimpleGrid>
      <Divider />
    </>
  );
}
