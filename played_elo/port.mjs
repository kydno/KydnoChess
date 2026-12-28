// Plain JavaScript version of the network, written from the README; `node port.mjs` checks it against test_rows.json.
import fs from "node:fs";
const dir = new URL(".", import.meta.url); const model = JSON.parse(fs.readFileSync(new URL("playedEloModel.json", dir)));
const raw = Buffer.from(model.weights, "base64"); const W = {}; let at = 0;
const half = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; return e === 0 ? s * f * 2 ** -24 : s * (1 + f / 1024) * 2 ** (e - 15); };
for (const [name, shape] of model.order) { const n = shape.reduce((a, b) => a * b, 1); W[name] = Array.from({ length: n }, (_, i) => half(raw.readUInt16LE(2 * (at + i)))); at += n; }
const clamp = (x, a, b) => Math.max(a, Math.min(b, x)), act = (v) => v.map((x) => (x < 0 ? 0.02 * x : x));
const dense = (n, x) => W[`${n}.bias`].map((b, o) => { let s = b; const w = W[`${n}.weight`]; for (let i = 0; i < x.length; i++) s += w[o * x.length + i] * x[i]; return s; });
const wc = (cp) => 100 / (1 + Math.exp(-0.00368208 * cp)), VAL = [0, 1, 3, 3, 5, 9];
export function inputs([cb, ca, ...r], pace) {
    const b = wc(cb), a = wc(ca), loss = Math.max(0, b - a), cl = Math.max(0, cb - ca), bal = r[3] > 127 ? r[3] - 256 : r[3], bit = (v, i) => (v >> i) & 1;
    return [b / 50 - 1, 1 - Math.abs(b - 50) / 50, Math.min(loss, 30) / 15, Math.log1p(cl / 15) / 2, Math.exp(-loss / 1.5), +(loss >= 10), cb / 1000, ca / 1000,
        Math.log(Math.max(1, r[0])) / 2 - 1.5, Math.min(r[1], 8) / 4 - 0.5, r[2] / 31 - 1, clamp(bal, -12, 12) / 8, Math.min(r[4], 100) / 50 - 1, Math.exp(-r[4] / 10), bit(r[5], 0), bit(r[5], 1), bit(r[5], 2), pace,
        ...[3, 4, 5, 6, 7].map((i) => bit(r[5], i)), ...[0, 1, 2].map((i) => bit(r[10], i)), Math.min(r[10] >> 4, 3) / 3, r[11] / 5, VAL[r[7]] / 5,
        +(loss >= 3), +(loss >= 20), +(loss < 0.5), clamp(ca - cb, 0, 300) / 300, Math.sqrt(Math.min(loss, 50)) / 4, +(loss < 0.5 && r[0] >= 20)];
}
export function rate(moves, seconds) {
    const pace = (Math.log(clamp(seconds, 15, 7200)) - 5.2) / 1.5, n = moves.length;
    const v = moves.map((m) => { const row = (m[8] - 1) * 64 + m[11]; return act(dense("b", act(dense("a", [...inputs(m, pace), ...W["emb.weight"].slice(row * 12, row * 12 + 12)])))); });
    const D = v[0].length, col = Array.from({ length: D }, (_, i) => i), mean = col.map((i) => v.reduce((s, x) => s + x[i], 0) / n);
    const std = col.map((i) => Math.sqrt(v.reduce((s, x) => s + (x[i] - mean[i]) ** 2, 0) / n + 1e-4));
    const score = v.map((x) => dense("att", x)); const heads = [0, 1, 2, 3].flatMap((h) => { const top = Math.max(...score.map((s) => s[h])), e = score.map((s) => Math.exp(s[h] - top)), t = e.reduce((a, b) => a + b, 0); return col.map((i) => v.reduce((s, x, k) => s + (x[i] * e[k]) / t, 0)); });
    const [o, l] = dense("o", act(dense("d", act(dense("c", [...mean, ...std, ...heads, Math.log(n) - 3.3, 3 / Math.sqrt(n) - 0.6, pace, pace * pace - 0.5])))));
    const logError = clamp(l, -3, 1.5); return { rating: o * 500 + 1500, logError, range: model.rangeFactor * 500 * Math.exp(logError) };
}
const rows = JSON.parse(fs.readFileSync(new URL("test_rows.json", dir))); let worst = 0;
for (const r of rows) worst = Math.max(worst, Math.abs(rate(r.moves, r.seconds).rating - r.rating));
console.log(`${rows.length} rows, largest difference ${worst.toFixed(4)} rating points`);
