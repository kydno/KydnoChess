import { createFileRoute } from "@tanstack/react-router";
import DatabaseView from "@/components/databases/DatabaseView";

// Databases opens straight into the explorer over all databases. The list of
// databases (add, import, settings) is in Files → Databases.
export const Route = createFileRoute("/databases/")({
  component: DatabaseView,
});
