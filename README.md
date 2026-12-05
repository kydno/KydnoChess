<div align="center">

<h1>KydnoChess</h1>

<p>Chess analysis, chess.com-style game review, AI move explanations and training.<br />
Runs in your browser, served from your own machine.</p>

<p><b>v1.0.0</b> · GPL-3.0 · a fork of <a href="https://github.com/franciscoBSalgueiro/en-croissant">En Croissant</a></p>

</div>

## What's in it

KydnoChess keeps everything En Croissant does: databases, lichess and chess.com import,
multi-engine UCI analysis, repertoire training with spaced repetition, puzzles and
position search. On top of that it adds the following.

**Game Review**
- A chess.com-style report for every opened game: eval graph, accuracy per player,
  and counts of Best, Excellent, Good, Inaccuracy, Mistake, Miss and Blunder moves.
  Click a count to jump to that move.
- Move-quality badges on the board, including for side-line moves you try yourself.
- Background pre-analysis of the whole game when you open it, with a live
  "~x seconds left" estimate. "Analyzed with <engine> · N nodes", and
  **Analyze again** re-runs it with your current default.

**Explain why (AI)**
- Ask an LLM (OpenAI, Anthropic or OpenRouter key) why a move was a blunder or
  the best move. It gets the game, the review and fresh engine lines.
- Explanations stack per move and show up on every move they mention.
  Ask follow-up questions in place.

**Engines**
- Settings → Engine Defaults: pick the engine and node budget (log-scale slider)
  for hints, your opponent, analysis and the in-game eval bar.
- Works out of the box with Lc0 networks: BT4, Little Demon 2 and Maia 1100
  (human-like opponent).
- Idle engines shut down automatically, so big networks don't pile up in memory.

**Play**
- Play against an engine or a friend, with an optional live eval bar and a
  per-game hint allowance.

**Home and databases**
- **Recent Games** brings together database games you analysed, games you played
  in KydnoChess and PGN files, each with its analysis status.
- An empty analysis board opens on **Suggested**: games to continue analysing,
  your games not analysed yet, and database games against the players you've
  been studying.
- Database → player overview shows all your games against that player. Click any
  of them to analyse it. Player names in reviews link straight there.

**Board**
- Coordinates inside the edge squares in the opposite square colour, chess.com style.

## Run it (browser)

Requirements: [Node](https://nodejs.org) with [pnpm](https://pnpm.io/installation),
and [Rust](https://rustup.rs). For Lc0 engines on macOS: `brew install lc0`.

```bash
pnpm install
pnpm web        # builds and starts the local backend, then serves http://localhost:1420
```

Open http://localhost:1420. See [WEB.md](./WEB.md) for how the browser port works.

Found a bug? [Open an issue](https://github.com/kydno/KydnoChess/issues).

Under the hood it's still a [Tauri](https://tauri.app) app: the Rust backend runs as a
local server and the desktop window is turned off.

## Security

- The local server listens on `127.0.0.1` only. It rejects other hosts, other
  origins and cross-site requests, and requires a custom header for anything
  that changes state. Don't expose ports 1420 or 1422 to a network.
- API keys for Explain why are kept in your browser's local storage, are sent
  only to the provider they belong to, and are never part of this repo.
- Requests to lichess and chess.com use the app's own User-Agent. Your browser's
  identity isn't forwarded.

## Versioning

KydnoChess started at **v1.0.0**. Every commit bumps the patch version by one
(1.0.0 → 1.0.1 → …): run `node scripts/bump-version.mjs` as part of each commit.
Work that isn't verified yet is released as **beta**: same plain version number,
commit message ending in `(beta)`, kept on a `vX.Y.Z-beta` branch. Once it's verified
it lands on `main` as one normal release. See [CLAUDE.md](./CLAUDE.md) for details.

## Credits

Built on [En Croissant](https://www.encroissant.org) by Francisco Salgueiro and
contributors. If you'd like to support the original project, you can do so
[here](https://encroissant.org/support). Chess engines:
[Leela Chess Zero](https://lczero.org) and [Maia](https://maiachess.com).

## License

GPL-3.0, like the project it's based on. Some bundled chess piece sets are
distributed under separate licenses.
