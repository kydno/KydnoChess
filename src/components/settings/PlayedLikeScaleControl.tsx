import { SegmentedControl } from "@mantine/core";
import { useAtom } from "jotai";
import { playedLikeScaleAtom } from "@/state/preAnalysis";
import type { RatingScaleName } from "@/utils/playedElo";

const SCALES: { value: RatingScaleName; label: string }[] = [
  { value: "chess.com", label: "chess.com" },
  { value: "lichess", label: "Lichess" },
];

export default function PlayedLikeScaleControl() {
  const [scale, setScale] = useAtom(playedLikeScaleAtom);
  return (
    <SegmentedControl data={SCALES} value={scale} onChange={setScale} style={{ flexShrink: 0 }} />
  );
}
