import { Autocomplete } from "@mantine/core";
import { IconSearch } from "@tabler/icons-react";
import { type ReactNode, useState } from "react";
import type { Event } from "@/bindings";
import { query_tournaments } from "@/utils/db";

export function EventSearchInput({
  label,
  value,
  file,
  rightSection,
  withinPortal = true,
  setValue,
}: {
  label: string;
  value?: string;
  /** One database, or several whose events are suggested together. */
  file: string | string[];
  rightSection?: ReactNode;
  withinPortal?: boolean;
  setValue: (val: string | undefined) => void;
}) {
  const [data, setData] = useState<Event[]>([]);

  async function handleChange(val: string) {
    setValue(val.trim().length === 0 ? undefined : val);

    if (val.trim().length === 0) {
      setData([]);
      return;
    }

    const files = Array.isArray(file) ? file : [file];
    const results = await Promise.all(
      files.map((f) =>
        query_tournaments(f, {
          name: val,
          options: {
            page: 1,
            pageSize: 5,
            skipCount: true,
            sort: "games_count",
            direction: "desc",
          },
        }).catch(() => ({ data: [] as Event[] })),
      ),
    );
    const seen = new Set<string>();
    setData(
      results
        .flatMap((r) => r.data)
        .sort((a, b) => b.games_count - a.games_count)
        .filter((e) => !!e.name && !seen.has(e.name) && !!seen.add(e.name))
        .slice(0, 5),
    );
  }
  return (
    <Autocomplete
      comboboxProps={{ withinPortal }}
      aria-label={label}
      value={value ?? ""}
      data={data.map((event) => event.name!)}
      filter={({ options }) => options}
      onChange={handleChange}
      rightSection={rightSection}
      leftSection={<IconSearch size="1rem" />}
      placeholder={label}
    />
  );
}
