import { createFileRoute } from "@tanstack/react-router";
import { z } from "zod";
import FilesPage from "@/components/files/FilesPage";

const searchSchema = z.object({
  /** "databases" opens the Databases list (add, import, settings). */
  filter: z.enum(["databases"]).optional(),
  /** With filter=databases: the database file to show selected. */
  db: z.string().optional(),
});

export const Route = createFileRoute("/files")({
  component: FilesPage,
  validateSearch: searchSchema,
  loader: ({ context: { loadDirs } }) => loadDirs(),
});
