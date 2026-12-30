import { Anchor } from "@mantine/core";
import { Fragment } from "react";
import { type MoveLink, splitMoves } from "@/utils/practice";

/** Text whose moves are links: clicking one plays the line up to it on the board. */
export default function MoveLinks({
  text,
  links,
  onShow,
}: {
  text: string;
  links: MoveLink[];
  onShow: (line: string[]) => void;
}) {
  return splitMoves(text, links).map((part, i) =>
    part.line ? (
      <Anchor
        key={i}
        component="button"
        type="button"
        inherit
        fw={600}
        underline="always"
        style={{ textUnderlineOffset: "0.3em", textDecorationThickness: "1px" }}
        aria-label={`Show ${part.text} on the board`}
        onClick={() => onShow(part.line!)}
      >
        {part.text}
      </Anchor>
    ) : (
      <Fragment key={i}>{part.text}</Fragment>
    ),
  );
}
