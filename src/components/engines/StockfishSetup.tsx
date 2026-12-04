import { notifications } from "@mantine/notifications";
import { resolve } from "@tauri-apps/api/path";
import { exists, readTextFile } from "@tauri-apps/plugin-fs";
import type { Platform } from "@tauri-apps/plugin-os";
import { useAtomValue, useSetAtom } from "jotai";
import { useEffect } from "react";
import { events } from "@/bindings";
import { enginesAtom } from "@/state/atoms";
import { getEnginesDir } from "@/utils/directories";
import { isStockfishName } from "@/utils/engineCatalog";
import {
  type Engine,
  engineSchema,
  fetchDownloadableEngines,
  installDownloadableEngine,
  isStockfishEngine,
  STOCKFISH_ID,
} from "@/utils/engines";
import { usePlatform } from "@/utils/files";
import { formatBytes } from "@/utils/format";

/**
 * Stockfish comes preinstalled: whenever no Stockfish engine is registered in
 * engines.json, it is downloaded from the Engines → Add → Download list for
 * this OS (same installer as that tab) and registered with the stable id
 * "stockfish", which every Settings → Engine Defaults role points at.
 *
 * The check reads engines.json straight from disk instead of trusting
 * enginesAtom, which reads as an empty list until the file has loaded. If the
 * file can't be read the setup does nothing, so a slow backend never triggers a
 * download or overwrites the user's engines. If the Stockfish binary is already
 * in the engines folder it is only registered, not downloaded again.
 *
 * Renders nothing; mounted once in the sidebar (always on screen).
 */

const NOTIFICATION_ID = "stockfish-setup";
const PROGRESS_ID = "stockfish_setup";

// Once per page load (StrictMode and HMR can run effects twice).
let started = false;

type DiskState = { engines: Engine[] } | null;

/** engines.json as stored, or null if it exists but can't be read right now. */
async function readEnginesFromDisk(): Promise<DiskState> {
  for (let attempt = 0; attempt < 10; attempt++) {
    try {
      const path = await resolve(await getEnginesDir(), "engines.json");
      if (!(await exists(path))) return { engines: [] };
      const raw: unknown = JSON.parse(await readTextFile(path));
      if (!Array.isArray(raw)) return null;
      const engines = raw.flatMap((e) => {
        const parsed = engineSchema.safeParse(e);
        return parsed.success ? [parsed.data] : [];
      });
      // Entries we couldn't parse still count as "the file has engines".
      if (engines.length !== raw.length) return null;
      return { engines };
    } catch {
      await new Promise((r) => setTimeout(r, 1000));
    }
  }
  return null;
}

async function ensureStockfish(
  os: Platform,
  setEngines: (update: (prev: Engine[] | Promise<Engine[]>) => Promise<Engine[]>) => void,
): Promise<void> {
  const disk = await readEnginesFromDisk();
  // Unreadable, or Stockfish already registered (its id is made stable on load).
  if (!disk || disk.engines.some(isStockfishEngine)) return;

  const { engines: catalog } = await fetchDownloadableEngines(os);
  const entry = catalog.find((e) => isStockfishName(e.name));
  if (!entry) return;

  const size = entry.downloadSize ? ` (${formatBytes(entry.downloadSize)})` : "";
  notifications.show({
    id: NOTIFICATION_ID,
    loading: true,
    title: "Setting up Stockfish",
    message: `Downloading Stockfish ${entry.version}${size}, the default engine for analysis, hints and games…`,
    autoClose: false,
    withCloseButton: true,
  });
  const unlisten = events.progressEvent.listen(({ payload }) => {
    if (payload.id !== PROGRESS_ID || payload.finished) return;
    notifications.update({
      id: NOTIFICATION_ID,
      loading: true,
      title: "Setting up Stockfish",
      message: `Downloading Stockfish ${entry.version}… ${Math.round(payload.progress)}%`,
      autoClose: false,
      withCloseButton: true,
    });
  });

  try {
    const installed = await installDownloadableEngine(entry, PROGRESS_ID, {
      reuseExisting: true,
    });
    setEngines(async (prev) => {
      const current = await prev;
      // enginesAtom can still hold its empty initial value; never let that
      // replace what's on disk.
      const base = current.length > 0 ? current : disk.engines;
      if (base.some(isStockfishEngine)) return base;
      const id = base.some((e) => e.id === STOCKFISH_ID) ? crypto.randomUUID() : STOCKFISH_ID;
      return [...base, { ...installed, id }];
    });
    notifications.update({
      id: NOTIFICATION_ID,
      loading: false,
      color: "green",
      title: "Stockfish is ready",
      message: "It's the default engine for analysis, hints, the eval bar and games.",
      autoClose: 5000,
    });
  } catch (e) {
    notifications.update({
      id: NOTIFICATION_ID,
      loading: false,
      color: "red",
      title: "Couldn't install Stockfish",
      message: `${e instanceof Error ? e.message : String(e)}. You can install it from Engines → Add → Download.`,
      autoClose: false,
    });
  } finally {
    (await unlisten)();
  }
}

export default function StockfishSetup() {
  // Subscribing mounts enginesAtom, so it starts loading engines.json now.
  useAtomValue(enginesAtom);
  const setEngines = useSetAtom(enginesAtom);
  const { os } = usePlatform();

  useEffect(() => {
    if (!os || started) return;
    started = true;
    void ensureStockfish(os, setEngines).catch(() => {});
  }, [os, setEngines]);

  return null;
}
