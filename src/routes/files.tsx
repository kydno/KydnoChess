import { createFileRoute } from "@tanstack/react-router";
import { z } from "zod";
import FilesPage from "@/components/files/FilesPage";

const searchSchema = z.object({
  /** Opens the list of databases or engines (add, import, settings) instead of the files. */
  filter: z.enum(["databases", "engines"]).optional(),
  /** With filter=databases: the database file to show selected. */
  db: z.string().optional(),
  /** With filter=engines: place in the list of the engine to show selected. */
  engine: z.number().optional(),
});

export const Route = createFileRoute("/files")({
  component: FilesPage,
  validateSearch: searchSchema,
  loader: ({ context: { loadDirs } }) => loadDirs(),
});
