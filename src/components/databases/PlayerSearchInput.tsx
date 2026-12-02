import { Autocomplete } from "@mantine/core";
import { IconSearch } from "@tabler/icons-react";
import { type ReactNode, useEffect, useState } from "react";
import type { Player } from "@/bindings";
import { query_players } from "@/utils/db";
import { compareNullable } from "@/utils/mergeSources";

/** Best-rated players matching `name` across `files`, without repeats. */
async function suggestPlayers(files: string[], name: string): Promise<Player[]> {
  const results = await Promise.all(
    files.map((file) =>
      query_players(file, {
        name,
        options: { page: 1, pageSize: 5, skipCount: true, sort: "elo", direction: "desc" },
      }).catch(() => ({ data: [] as Player[] })),
    ),
  );
  const seen = new Set<string>();
  return results
    .flatMap((r) => r.data)
    .sort((a, b) => compareNullable(a.elo, b.elo, true))
    .filter((p) => !!p.name && !seen.has(p.name) && !!seen.add(p.name))
    .slice(0, 5);
}

export function PlayerSearchInput({
  label,
  value,
  file,
  rightSection,
  withinPortal = true,
  setValue,
}: {
  label: string;
  value?: string;
  /** One database, or several whose players are suggested together. */
  file: string | string[];
  rightSection?: ReactNode;
  withinPortal?: boolean;
  setValue: (val: string | undefined) => void;
}) {
  const [suggestions, setSuggestions] = useState<{
    file: string;
    players: Player[];
  }>();
  const name = value ?? "";
  const fileKey = Array.isArray(file) ? file.join("\n") : file;
  const data = suggestions?.file === fileKey && name.trim().length > 0 ? suggestions.players : [];

  function handleChange(val: string) {
    setValue(val.trim().length === 0 ? undefined : val);
  }

  useEffect(() => {
    let active = true;

    const timeout = setTimeout(() => {
      if (name.trim().length === 0) return;

      void suggestPlayers(fileKey.split("\n").filter(Boolean), name).then((players) => {
        if (active) setSuggestions({ file: fileKey, players });
      });
    }, 100);

    return () => {
      active = false;
      clearTimeout(timeout);
    };
  }, [fileKey, name]);
  return (
    <Autocomplete
      comboboxProps={{ withinPortal }}
      aria-label={label}
      value={name}
      data={data.map((player) => player.name!)}
      filter={({ options }) => options}
      onChange={handleChange}
      rightSection={rightSection}
      rightSectionWidth={rightSection ? 36 : undefined}
      rightSectionProps={{ style: { zIndex: "auto" } }}
      leftSection={<IconSearch size="1rem" />}
      placeholder={label}
    />
  );
}
