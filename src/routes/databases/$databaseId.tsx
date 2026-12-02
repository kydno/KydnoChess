import { createFileRoute, redirect } from "@tanstack/react-router";
import { activeDatabaseViewStore } from "@/state/store/database";
import { getDatabases } from "@/utils/db";

// Old links to one database: open the explorer filtered to that database.
export const Route = createFileRoute("/databases/$databaseId")({
  beforeLoad: async ({ params }) => {
    const dbs = (await getDatabases()).filter((db) => db.type === "success");
    const db = dbs.find((d) => d.title === params.databaseId || d.file === params.databaseId);
    if (db) {
      activeDatabaseViewStore.getState().showOnlySource(
        db.file,
        dbs.map((d) => d.file),
      );
    }
    throw redirect({ to: "/databases" });
  },
});
