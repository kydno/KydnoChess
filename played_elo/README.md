# "Played like" network

`playedEloModel.json`: `weights` is base64 of little-endian 16-bit floats, in the order and shapes listed in `order`
(matrices are row by row: outputs x inputs). `test_rows.json` has 20 test games with every move's facts, the 35 inputs of the
first move and the expected output, computed in 64-bit like JavaScript. `encoder.rs` is the exact encoder used.

## Facts per move
One row per move of the player that has an eval before and after it. White's first move is never used, because
Lichess gives no eval for the start position: **leave it out in the app too**. At most 200 moves. Squares are a1=0 .. h8=63, `^ 56` for Black.
In `test_rows.json` a move is `[cpBefore, cpAfter, r0 .. r11]`, evals from the mover's side as in `playedElo.ts` (limited to +-1000, mate = +-1000, finished games as in `whiteCp`):

| | content |
|---|---|
| r0, r1, r2 | `legal`, `legalCaptures`, `pieces` as in `playedElo.ts` |
| r3 | `balance` as a signed byte (add 256 if negative) |
| r4 | `ply` (max 255) |
| r5 | bits: 0 in check, 1 capture, 2 recapture (these three as in `playedElo.ts`), 3 gives check, 4 castling, 5 promotion, 6 target square attacked by the enemy, 7 target square defended by us (not counting the moving piece) |
| r6, r7 | role moved 1-6 (P N B R Q K), role captured 0-5 |
| r8, r9 | from, to (castling: the king's real target square) |
| r10 | bits: 0 from-square attacked by the enemy, 1 from-square defended by us, 2 target attacked by an enemy pawn; bits 4-7: our N B R Q that are attacked and undefended |
| r11 | highest value of an enemy piece we attack that is undefended (P1 N3 B3 R5 Q9) |

Attacks are counted on the board before the move.

## 35 inputs per move
0-17 are exactly `moveInputs` in `playedElo.ts`. With `loss = max(0, before - after)` in win chance:
18-22 bits 3-7 of r5; 23-25 bits 0-2 of r10; 26 min(r10 >> 4, 3)/3; 27 r11/5; 28 value of the captured piece/5;
29 loss >= 3; 30 loss >= 20; 31 loss < 0.5; 32 clamp(cpAfter - cpBefore, 0, 300)/300; 33 sqrt(min(loss, 50))/4; 34 loss < 0.5 and r0 >= 20.
Then 12 more from the table `emb`, row `(r6 - 1) * 64 + r9`.

## Layers (`act(x) = x < 0 ? 0.02 x : x`)
1. Per move: `v = act(b(act(a(47 inputs))))`, 96 numbers.
2. Over the n moves: `mean`; `std = sqrt(average of (v - mean)^2 + 0.0001)`; and 4 attention averages: `att(v)` gives 4 scores per move, softmax over the moves separately for each of the 4, then the weighted sum of `v`.
3. Join `[mean, std, attention 1, 2, 3, 4, gameInputs]` (580 numbers; `gameInputs` as in `playedElo.ts`).
4. `out = o(act(d(act(c(joined)))))`; `rating = out[0] * 500 + 1500` on the Lichess scale; `logError = clamp(out[1], -3, 1.5)`.
5. Range that holds the rating about two times in three: `rating +- rangeFactor * 500 * exp(logError)`.
