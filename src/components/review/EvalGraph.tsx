import { Box, Tooltip } from "@mantine/core";
import { useElementSize } from "@mantine/hooks";
import equal from "fast-deep-equal";
import { useContext, useMemo, useState } from "react";
import { useStore } from "zustand";
import { useAtomValue } from "jotai";
import { TreeStateContext } from "@/components/common/TreeStateContext";
import { activeTabAtom } from "@/state/atoms";
import { preAnalysisRunningFamily } from "@/state/preAnalysis";
import { classColor, computeReview } from "@/utils/review";
import { useReviewExtras } from "./useReviewExtras";

/**
 * Chess.com-style evaluation graph: White's winning chances as a white area
 * over a dark background. Dots mark inaccuracies, mistakes, misses and
 * blunders. Click anywhere to jump to that move.
 *
 * Only scored moves are drawn. Moves without a score yet are a greyed-out
 * placeholder, which pulses like a skeleton while the background game
 * pre-analysis is working through them.
 */
export default function EvalGraph({ height = 90 }: { height?: number }) {
  const store = useContext(TreeStateContext)!;
  const root = useStore(store, (s) => s.root);
  const position = useStore(store, (s) => s.position);
  const goToMove = useStore(store, (s) => s.goToMove);
  const { ref, width } = useElementSize();
  const [hover, setHover] = useState<number | null>(null);
  const activeTab = useAtomValue(activeTabAtom);
  const preAnalysing = useAtomValue(preAnalysisRunningFamily(activeTab ?? ""));

  const extras = useReviewExtras();
  const review = useMemo(() => computeReview(root, extras), [root, extras]);
  const pts = review.points;
  if (pts.length === 0) return null;

  const pad = 4;
  const w = Math.max(width, 1);
  const h = height;
  const x = (i: number) =>
    pts.length === 1 ? w / 2 : (i / (pts.length - 1)) * (w - 2 * pad) + pad;
  const y = (win: number) => h - (win / 100) * h;

  // Each point owns the band halfway to its neighbours.
  const half = pts.length > 1 ? (x(1) - x(0)) / 2 : w / 2;
  const left = (i: number) => Math.max(0, x(i) - half);
  const right = (i: number) => Math.min(w, x(i) + half);

  // Contiguous runs of scored / unscored moves.
  const runs: { scored: boolean; start: number; end: number }[] = [];
  pts.forEach((p, i) => {
    const last = runs[runs.length - 1];
    if (last && last.scored === p.scored) last.end = i;
    else runs.push({ scored: p.scored, start: i, end: i });
  });

  const areaFor = (start: number, end: number) =>
    `M ${left(start)} ${h} L ${left(start)} ${y(pts[start].whiteWin)} ` +
    pts
      .slice(start, end + 1)
      .map((p, k) => `L ${x(start + k)} ${y(p.whiteWin)}`)
      .join(" ") +
    ` L ${right(end)} ${y(pts[end].whiteWin)} L ${right(end)} ${h} Z`;

  const current = pts.findIndex((p) => equal(p.path, position));
  const markClasses = new Set(["inaccuracy", "mistake", "miss", "blunder"]);

  const indexAt = (clientX: number, rect: DOMRect) => {
    const rel = (clientX - rect.left - pad) / (rect.width - 2 * pad);
    return Math.max(0, Math.min(pts.length - 1, Math.round(rel * (pts.length - 1))));
  };

  const hovered = hover !== null ? pts[hover] : null;

  return (
    <Tooltip
      label={
        hovered
          ? `${Math.ceil(hovered.ply / 2)}${hovered.ply % 2 === 1 ? "." : "..."} ${hovered.san ?? ""}${
              hovered.scored
                ? `  ·  White ${hovered.whiteWin.toFixed(0)}%`
                : preAnalysing
                  ? "  ·  analysing…"
                  : "  ·  not analysed yet"
            }`
          : ""
      }
      opened={hovered !== null}
      position="top"
      withinPortal
    >
      <Box
        ref={ref}
        h={h}
        style={{
          borderRadius: 6,
          overflow: "hidden",
          background: "#403d39",
          cursor: "pointer",
          position: "relative",
        }}
        onMouseMove={(e) => setHover(indexAt(e.clientX, e.currentTarget.getBoundingClientRect()))}
        onMouseLeave={() => setHover(null)}
        onClick={(e) => {
          const i = indexAt(e.clientX, e.currentTarget.getBoundingClientRect());
          goToMove(pts[i].path);
        }}
      >
        {width > 0 && (
          <svg width={w} height={h} style={{ display: "block" }} aria-label="Evaluation graph">
            {runs.map((r) =>
              r.scored ? (
                <path key={`s${r.start}`} d={areaFor(r.start, r.end)} fill="#f8f8f8" />
              ) : (
                <rect
                  key={`u${r.start}`}
                  x={left(r.start)}
                  y={0}
                  width={right(r.end) - left(r.start)}
                  height={h}
                  fill="#6b6762"
                  opacity={preAnalysing ? 0.5 : 0.28}
                >
                  {preAnalysing && (
                    <animate
                      attributeName="opacity"
                      values="0.25;0.6;0.25"
                      dur="1.4s"
                      repeatCount="indefinite"
                    />
                  )}
                </rect>
              ),
            )}
            <line
              x1={0}
              x2={w}
              y1={h / 2}
              y2={h / 2}
              stroke="#8b8987"
              strokeWidth={1}
              opacity={0.6}
            />
            {current >= 0 && (
              <line
                x1={x(current)}
                x2={x(current)}
                y1={0}
                y2={h}
                stroke="#5d9948"
                strokeWidth={2}
                opacity={0.9}
              />
            )}
            {hover !== null && (
              <line x1={x(hover)} x2={x(hover)} y1={0} y2={h} stroke="#8b8987" strokeWidth={1} />
            )}
            {pts.map((p, i) =>
              p.cls && markClasses.has(p.cls) ? (
                <circle
                  key={p.path.length}
                  cx={x(i)}
                  cy={y(p.whiteWin)}
                  r={4}
                  fill={classColor(p.cls)}
                  stroke="#262421"
                  strokeWidth={1}
                />
              ) : null,
            )}
          </svg>
        )}
      </Box>
    </Tooltip>
  );
}
