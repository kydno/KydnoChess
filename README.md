<div align="center">

<h1>KydnoChess</h1>

<p>Chess analysis, Chess.com-style game review, AI move explanations and training.<br />
Runs in your browser, served from your own machine.</p>

<p>GPL-3.0 · a fork of <a href="https://github.com/franciscoBSalgueiro/en-croissant">En Croissant</a></p>

</div>

## What's in it

KydnoChess keeps most of what En Croissant does: databases, Lichess and Chess.com import,
multi-engine UCI analysis, repertoire training with spaced repetition, puzzles and
position search. Its Game Review replaces En Croissant's report, so options such as
marking novelties are gone. New here:

**Game Review**

- **Analyze game** gives a Chess.com-style report: eval graph, accuracy per player,
  and counts of Best, Excellent, Good, Inaccuracy, Mistake, Miss and Blunder moves.
  Click a count to jump to that move.
- Move-quality badges on the board, including for side-line moves you try yourself.
- The whole game is analysed in the background, with a live "~x seconds left" estimate.
  It can start by itself when you open a game (Settings → Engine Defaults, off by
  default). "Analyzed with <engine> · N nodes" says what was used, and **Analyze
  again** re-runs it with your current default. If that hasn't changed, it
  says so; click once more to run it again anyway.
- **Played like** estimates the rating each player performed at, on the Chess.com or
  Lichess scale. It needs Stockfish. One game says little: on 1,446 Chess.com test
  games it was 200 points off on average, and players above 800 usually come out too low.

**Today (home screen)**

- With a linked Chess.com or Lichess account whose games you've downloaded once, the home
  screen fetches your new games by itself and reviews your latest 60 in the background.
  That uses one processor thread and pauses during a game, puzzle or analysis. Bullet
  games and games under seven moves each are left out.
- **One thing to fix** names the mistake that cost you the most and keeps coming back,
  such as "You left a piece hanging in 5 of your last 20 games", with links to the moves.
  A piece left hanging for several moves counts once. There are five kinds: pieces left
  hanging, pieces you could have won, checkmates you walked into, checkmates you missed,
  and won games that ended in stalemate. Without a clear pattern in at least ten games
  it isn't shown.
- **Is it getting rarer?** shows what percentage of your moves were that mistake, for every
  ten games you played. Small ups and downs are ordinary luck, so it only says yes or no
  when the difference is bigger than that.
- **Today's practice** is up to six of your own mistakes, that one first, and any puzzles
  you missed that are due, at most ten positions. It's shorter when less is due. The
  same position never comes twice in a day, and each game gives at most one mistake. What you miss comes back the next day, then
  less and less often. Any move that keeps your position counts, not only the engine's
  favourite.
- Each position first asks **What is your opponent threatening?**, the question to ask
  before every move. The home screen shows how often you spotted it this week.
- Everything you try stays listed beside the board, with a short reason read off the
  position: why nothing was in danger, what a good move does, and what went wrong in your
  game. Click a move in the list to see it played out.

**Explain why (AI)**

- Ask an LLM (OpenAI, Anthropic or OpenRouter key) why a move was a blunder or
  the best move. It gets the game, the review and fresh engine lines.
- Explanations stack per move and show up on every move they mention.
  Ask follow-up questions in place. They are saved with the game until you delete them.
- Pick the model and how hard it thinks. The picker shows how well each model plays
  chess by itself at each effort level it was tested at, from the
  [LLM Chess Benchmark](https://chessbenchllm.onrender.com/).

**Puzzles**

- Make puzzles from your own games: choose whose games, how many (up to as many as
  there are) and how long the engine looks. It tries some of the games first to say how
  many puzzles to expect, on the low side. Single winning moves count too. Puzzles get a
  rating on the Lichess puzzle scale, estimated by a small neural network and a few quick
  Stockfish searches: 145 points off on average on 12,000 Lichess puzzles it never saw.
- Solve a puzzle after a hint, without a wrong move, and the history shows an orange
  lightbulb instead of a cross. It still doesn't count as solved for your accuracy.
- You have a puzzle rating of your own, on the same scale as the puzzles'. Each result
  moves it: more for a surprising one, less for a puzzle you've done before.
- **View game** on a finished puzzle opens the game it came from at that position and
  analyses it.
- Tick several sets to take turns between them. Adaptive difficulty follows your puzzle
  history, and the timer pauses while you're away.

**Engines**

- Settings → Engine Defaults: pick the engine and node budget (log-scale slider)
  for hints, analysis and the in-game eval bar. Your opponent is the engine you last
  played against.
- Add engines and change their settings under **Files → Engines**.
- Knows the ratings and best settings of the Lc0 networks BT4, Little Demon 2 and Maia
  (human-like opponents). You download Lc0 and the networks yourself.
- Idle engines shut down automatically, so big networks don't pile up in memory.

**Play**

- Play against an engine or a friend, with an optional live eval bar and a
  per-game hint allowance.
- Lose a game after five or more moves and its review opens by itself (Settings →
  Engine Defaults turns this off).

**Files and databases**

- **Files** has your PGN files, databases, puzzle sets and engines in one place.
- Games you finish here are saved to a **KydnoChess** database, listed and explored like
  the imported ones (not aborted games, or games between two engines).
- **Explore** on a database opens it in the Databases tab, which names what it's showing
  next to its title.
- Settings → Board → **Keep the explorer open** gives the explorer a tab of its own beside
  the games you open from it (off by default).
- **Recent Games** brings together database games you analysed, games you played
  in KydnoChess and PGN files, each with its analysis status.
- An empty analysis board opens on **Suggested**: games to continue analysing,
  your games not analysed yet, and database games against the players you've
  been studying.
- Database → player overview shows all your games against that player. Click any
  of them to analyse it. Player names in reviews link straight there.

**Board**

- Coordinates inside the edge squares in the opposite square colour, Chess.com style.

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
  origins, cross-site requests and links that open it as a page, and requires a
  custom header for anything that changes state or fetches from other sites.
  Don't expose ports 1420 or 1422 to a network.
- API keys for Explain why are kept in your browser's local storage, are sent
  only to the provider they belong to, and are never part of this repo.
- Requests to Lichess and Chess.com use the app's own User-Agent. Your browser's
  identity isn't forwarded.

## Versioning

KydnoChess started at **v1.0.0**. Every commit bumps the version by one
(1.1.5 → 1.1.6 → …): run `node scripts/bump-version.mjs` as part of each commit. The last
two parts stay single digits, so 1.1.9 is followed by 1.2.0.
Work that isn't verified yet is released as **beta**: same plain version number,
commit message ending in `(beta)`, kept on a `vX.Y.Z-beta` branch. Once it's verified
it lands on `main` as one normal release. See [CLAUDE.md](./CLAUDE.md) for details.

## Credits

Built on [En Croissant](https://www.encroissant.org) by Francisco Salgueiro and
contributors, including their fixes up to 20 December 2026 that don't change how the app
looks. If you'd like to support the original project, you can do so
[here](https://encroissant.org/support). Chess engines:
[Leela Chess Zero](https://lczero.org) and [Maia](https://maiachess.com).

## License

GPL-3.0, like the project it's based on. Some bundled chess piece sets are
distributed under separate licenses.
