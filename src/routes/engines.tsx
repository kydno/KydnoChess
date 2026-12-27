import { createFileRoute, redirect } from "@tanstack/react-router";

/** Engines used to have a page of their own; now they are part of Files. */
export const Route = createFileRoute("/engines")({
  beforeLoad: () => {
    throw redirect({ to: "/files", search: { filter: "engines" }, replace: true });
  },
});
