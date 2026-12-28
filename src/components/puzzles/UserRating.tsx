import { Paper, Text } from "@mantine/core";
import { useState } from "react";
import type { UserPuzzleRating } from "@/utils/puzzleRating";
import classes from "./UserRating.module.css";

/** Your own puzzle rating. After each result, what it did floats off as "+8" or "-12". */
function UserRating({ rating, results }: UserPuzzleRating) {
  const [shown, setShown] = useState({ rating, results, change: 0, id: 0 });
  if (rating !== shown.rating || results !== shown.results) {
    setShown({
      rating,
      results,
      // Fewer results: the history was cleared, nothing to celebrate.
      change: results < shown.results ? 0 : rating - shown.rating,
      id: shown.id + 1,
    });
  }
  const { change, id } = shown;

  return (
    <Paper withBorder p="xs">
      <Text size="xs" c="dimmed" truncate>
        Your rating
      </Text>
      <Text fw={700} size="lg" component="div" className={classes.value}>
        {results > 0 ? rating : "-"}
        {change !== 0 && (
          <Text
            key={id}
            span
            role="status"
            className={classes.change}
            c={change > 0 ? "green" : "red"}
          >
            {change > 0 ? `+${change}` : change}
          </Text>
        )}
      </Text>
    </Paper>
  );
}

export default UserRating;
