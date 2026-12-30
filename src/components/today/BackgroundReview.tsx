import { useAtomValue, useStore } from "jotai";
import { useEffect } from "react";
import { enginesAtom, sessionsAtom } from "@/state/atoms";
import { reviewRequestAtom } from "@/state/today";
import { reviewEngine, reviewLatestGames } from "@/utils/backgroundReview";

/** Reviews your latest games for the home screen's Today section, whatever page is open. */
export default function BackgroundReview() {
  const store = useStore();
  const request = useAtomValue(reviewRequestAtom);
  const engines = useAtomValue(enginesAtom);
  const sessions = useAtomValue(sessionsAtom);
  const engineId = engines ? reviewEngine(store)?.id : undefined;
  const accounts = sessions.map((s) => s.chessCom?.username ?? s.lichess?.username ?? "").join(" ");

  useEffect(() => {
    if (!engineId || !accounts) return;
    const abort = new AbortController();
    const review = () => reviewLatestGames(store, abort.signal);
    // With the app open in several browser tabs, one of them does the work.
    const running = navigator.locks
      ? navigator.locks.request("today-review", { signal: abort.signal }, review)
      : review();
    running.catch((e) => {
      if (!abort.signal.aborted) console.error(e);
    });
    return () => abort.abort();
  }, [store, request, engineId, accounts]);

  return null;
}
