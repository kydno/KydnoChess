import {
  CheckIcon,
  Combobox,
  Group,
  InputBase,
  Loader,
  ScrollArea,
  Text,
  useCombobox,
} from "@mantine/core";
import { useDebouncedValue } from "@mantine/hooks";
import { useRef, useState } from "react";
import useSWRImmutable from "swr/immutable";
import { query_players } from "@/utils/db";
import { pickPlayer } from "@/utils/generatePuzzles";

/** Option value for "no particular player" (can't clash with a player name). */
const EVERYONE = "\0everyone";
const EVERYONE_LABEL = "Everyone's games";

/** Whose games to use: everyone's, one player's, or several picked with Shift held. */
export default function PlayerSelect({
  file,
  loading,
  common,
  value,
  onChange,
}: {
  file: string;
  loading: boolean;
  /** Shown before anything is typed. */
  common: string[];
  /** Empty for everyone. */
  value: string[];
  onChange: (value: string[]) => void;
}) {
  const [search, setSearch] = useState("");
  const [settledSearch] = useDebouncedValue(search.trim(), 150);
  const query = search.trim() && settledSearch;
  // Whether Shift was down for the click or Enter that picked an option.
  const shift = useRef(false);
  const combobox = useCombobox({
    onDropdownOpen: () => combobox.updateSelectedOptionIndex("active"),
    onDropdownClose: () => {
      combobox.resetSelectedOption();
      setSearch("");
    },
  });

  const { data: found } = useSWRImmutable(
    query ? ["puzzle-player-search", file, query] : null,
    async () => {
      const players = await query_players(file, {
        name: query,
        options: { page: 1, pageSize: 20, skipCount: true, sort: "elo", direction: "desc" },
      });
      return players.data.flatMap((p) => (p.name ? [p.name] : []));
    },
    { shouldRetryOnError: false, keepPreviousData: true },
  );

  // Picked players keep their place, so the list doesn't jump while picking.
  const names = query ? (found ?? []) : [...new Set([...common, ...value])];
  const label = value.length > 0 ? value.join(", ") : EVERYONE_LABEL;

  const option = (key: string, text: string, picked: boolean) => (
    <Combobox.Option value={key} key={key} active={picked} aria-selected={picked}>
      <Group gap="xs" wrap="nowrap">
        {picked && <CheckIcon size={12} opacity={0.4} style={{ flexShrink: 0 }} />}
        <Text span inherit truncate>
          {text}
        </Text>
      </Group>
    </Combobox.Option>
  );

  return (
    <Combobox
      store={combobox}
      onOptionSubmit={(key) => {
        const several = shift.current;
        shift.current = false;
        onChange(pickPlayer(value, key === EVERYONE ? null : key, several));
        if (!several) combobox.closeDropdown();
      }}
    >
      <Combobox.Target>
        <InputBase
          label="Whose games"
          disabled={loading}
          rightSection={loading ? <Loader size="xs" /> : <Combobox.Chevron />}
          rightSectionPointerEvents="none"
          value={combobox.dropdownOpened ? search : label}
          // While searching, what's picked stays readable behind the cursor.
          placeholder={label}
          title={value.length > 1 ? label : undefined}
          onChange={(e) => {
            setSearch(e.currentTarget.value);
            combobox.openDropdown();
            combobox.updateSelectedOptionIndex();
          }}
          onKeyDown={(e) => {
            shift.current = e.shiftKey;
          }}
          onClick={() => combobox.openDropdown()}
          onFocus={() => combobox.openDropdown()}
          onBlur={() => combobox.closeDropdown()}
        />
      </Combobox.Target>
      <Combobox.Dropdown
        onMouseDownCapture={(e) => {
          shift.current = e.shiftKey;
        }}
      >
        <Combobox.Options aria-multiselectable>
          <ScrollArea.Autosize mah={260} type="scroll" scrollbarSize={6}>
            {option(EVERYONE, EVERYONE_LABEL, value.length === 0)}
            {names.map((name) => option(name, name, value.includes(name)))}
            {query && found?.length === 0 && (
              <Combobox.Empty>No player by that name</Combobox.Empty>
            )}
          </ScrollArea.Autosize>
        </Combobox.Options>
      </Combobox.Dropdown>
    </Combobox>
  );
}
