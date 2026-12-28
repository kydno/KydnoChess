# "Played like" model files

Hand-over files for porting the new "Played like" network to KydnoChess. This branch holds no app code and isn't meant to be merged.
The model rates a player from one game, on the Lichess scale. It is not calibrated for Chess.com yet.

Start with `played_elo/README.md`: the exact inputs and layers. `node played_elo/port.mjs` checks a plain JavaScript version against `test_rows.json`.
`scores.md` compares the current and the new model on the same test games. `SHA256SUMS.txt` has the checksums.

## Data and splits
Games: Lichess rated games of October 2026 with server evals (the current model used November): 924,085 training player-games from about 555,000 games.
Split by a hash of the player name; names were never written by the encoder. A training game has two training players, so no test player and no test game was seen in training.
The scores in `played_elo/scores.md` are on games that had not been scored before: up to 900 player-games per 100 rating points, fewer at the extremes.
Players of the test set may be in the November games the current model was trained on, which again can only flatter the current model.

Missing evals: a move is left out when the eval before or after it is missing, and White's first move is always left out. At least 8 moves are needed.
Eval source: the [%eval] comments in Lichess's own PGNs. They do not state nodes, depth or engine version. The app's 30,000-node Stockfish 19 evals are a different source, so check the scale on evals made by the app.
Clock times are not used, only the time control.

The training games come from the Lichess open database (CC0).
