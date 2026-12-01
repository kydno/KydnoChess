import { ScrollArea, Stack } from "@mantine/core";
import ExplainPanel from "@/components/review/ExplainPanel";
import GameReview from "@/components/review/GameReview";

/**
 * Report tab: the chess.com-style Game Review, filled in by live analysis and
 * the background game pre-analysis, plus AI "Explain why" for the selected move.
 */
function ReportPanel() {
  return (
    <ScrollArea offsetScrollbars>
      <Stack mb="lg" gap="sm" mr="xs">
        <GameReview />
        <ExplainPanel />
      </Stack>
    </ScrollArea>
  );
}

export default ReportPanel;
