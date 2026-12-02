import { describe, expect, it } from "vitest";
import type { QueryResponse } from "@/bindings";
import { compareNullable, mergeSortedPage, queryMergedPage } from "../mergeSources";

type Player = { name: string | null; elo: number | null };

const byEloDesc = (a: Player, b: Player) => compareNullable(a.elo, b.elo, true);

/** Sorts like the backend: by elo (missing last), then name, same direction. */
function sortLikeDb(rows: Player[], desc: boolean) {
    return [...rows].sort(
        (a, b) => compareNullable(a.elo, b.elo, desc) || compareNullable(a.name, b.name, desc),
    );
}

/** A fake database: returns its first `limit` rows, sorted, plus the total. */
function source(rows: Player[], desc = true) {
    const sorted = sortLikeDb(rows, desc);
    return async (limit: number): Promise<QueryResponse<Player[]>> => ({
        data: sorted.slice(0, limit),
        count: sorted.length,
    });
}

describe("compareNullable", () => {
    it("orders numbers and strings in both directions", () => {
        expect(compareNullable(1, 2, false)).toBeLessThan(0);
        expect(compareNullable(1, 2, true)).toBeGreaterThan(0);
        expect(compareNullable("a", "b", false)).toBeLessThan(0);
        expect(compareNullable("a", "a", true)).toBe(0);
    });

    it("puts missing values last whatever the direction", () => {
        expect(compareNullable(null, 5, false)).toBeGreaterThan(0);
        expect(compareNullable(null, 5, true)).toBeGreaterThan(0);
        expect(compareNullable(5, undefined, true)).toBeLessThan(0);
        expect(compareNullable(null, undefined, true)).toBe(0);
    });
});

describe("mergeSortedPage", () => {
    it("interleaves sorted lists", () => {
        const a = [5, 3, 1];
        const b = [4, 2];
        const page = mergeSortedPage([a, b], (x, y) => y - x, 0, 10);
        expect(page.map((p) => [p.item, p.list])).toEqual([
            [5, 0],
            [4, 1],
            [3, 0],
            [2, 1],
            [1, 0],
        ]);
    });

    it("slices a later page and stops at the end", () => {
        const page = mergeSortedPage(
            [
                [5, 3, 1],
                [4, 2],
            ],
            (x, y) => y - x,
            3,
            3,
        );
        expect(page.map((p) => p.item)).toEqual([2, 1]);
        expect(mergeSortedPage([[1], []], (x, y) => x - y, 5, 3)).toEqual([]);
    });

    it("keeps each list's own order for ties and gives ties to the earlier list", () => {
        const a = [
            { k: 1, id: "a1" },
            { k: 1, id: "a2" },
        ];
        const b = [{ k: 1, id: "b1" }];
        const page = mergeSortedPage([a, b], (x, y) => x.k - y.k, 0, 10);
        expect(page.map((p) => p.item.id)).toEqual(["a1", "a2", "b1"]);
    });
});

describe("queryMergedPage", () => {
    const chesscom: Player[] = Array.from({ length: 23 }, (_, i) => ({
        name: `c${i}`,
        elo: i % 4 === 0 ? null : 1000 + (i % 5) * 100,
    }));
    const lichess: Player[] = Array.from({ length: 17 }, (_, i) => ({
        name: `l${i}`,
        elo: 1050 + (i % 3) * 100,
    }));
    const fetchers: Record<string, (limit: number) => Promise<QueryResponse<Player[]>>> = {
        "chesscom.duckdb": source(chesscom),
        "lichess.duckdb": source(lichess),
    };

    async function page(n: number, size: number) {
        return queryMergedPage<Player>({
            files: ["chesscom.duckdb", "lichess.duckdb"],
            page: n,
            pageSize: size,
            fetchTop: (file, limit) => fetchers[file](limit),
            compare: byEloDesc,
            keyOf: (p) => p.name ?? "",
        });
    }

    it("sums the counts and tags every row with its source", async () => {
        const res = await page(1, 5);
        expect(res.count).toBe(40);
        expect(res.data).toHaveLength(5);
        for (const row of res.data) {
            expect(row.source).toBe(
                row.name?.startsWith("c") ? "chesscom.duckdb" : "lichess.duckdb",
            );
            expect(row.rowKey).toContain(row.source);
        }
    });

    it.each([1, 3, 7, 10, 25])(
        "pages through every row once, sorted (page size %i)",
        async (size) => {
            const seen: { name: string | null; elo: number | null; rowKey: string }[] = [];
            for (let n = 1; ; n++) {
                const res = await page(n, size);
                if (res.data.length === 0) break;
                expect(res.data.length).toBeLessThanOrEqual(size);
                seen.push(...res.data);
            }
            expect(seen).toHaveLength(40);
            expect(new Set(seen.map((r) => r.rowKey)).size).toBe(40);
            for (let i = 1; i < seen.length; i++) {
                expect(byEloDesc(seen[i - 1], seen[i])).toBeLessThanOrEqual(0);
            }
            // Players without a rating come last.
            expect(seen.slice(-6).every((r) => r.elo === null)).toBe(true);
        },
    );

    it("returns no count when a source skipped counting", async () => {
        const res = await queryMergedPage<Player>({
            files: ["a", "b"],
            page: 1,
            pageSize: 5,
            fetchTop: async (file) => ({ data: [], count: file === "a" ? 3 : null }),
            compare: byEloDesc,
            keyOf: (p) => p.name ?? "",
        });
        expect(res.count).toBeNull();
    });
});
