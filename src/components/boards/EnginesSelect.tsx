import { Select } from "@mantine/core";
import { useAtomValue } from "jotai";
import { useEffect } from "react";
import { engineSelectOptions } from "@/components/engines/engineSelectOptions";
import { enginesAtom } from "@/state/atoms";
import type { LocalEngine } from "@/utils/engines";

export function EnginesSelect({
  engine,
  setEngine,
  preferredId,
}: {
  preferredId?: string | null;
  engine: LocalEngine | null;
  setEngine: (engine: LocalEngine | null) => void;
}) {
  const allEngines = useAtomValue(enginesAtom);
  const engines = (allEngines ?? []).filter((e): e is LocalEngine => e.type === "local");

  useEffect(() => {
    if (engines.length === 0) return;
    // None yet, or one that has been removed since.
    if (engine === null || !engines.some((e) => e.id === engine.id)) {
      setEngine(engines.find((e) => e.id === preferredId) ?? engines[0]);
    } else {
      const updatedEngine = engines.find((e) => e.id === engine.id);
      if (updatedEngine && updatedEngine !== engine) {
        setEngine(updatedEngine);
      }
    }
  }, [engine, engines, setEngine, preferredId]);

  return (
    <Select
      allowDeselect={false}
      {...engineSelectOptions(engines)}
      value={engine?.id ?? ""}
      onChange={(e) => {
        setEngine(engines.find((engine) => engine.id === e) ?? null);
      }}
    />
  );
}
