import type { QueryResponse } from "@/bindings";

/** A row from one of several databases shown together. */
export type Sourced<T> = T & {
    /** Database file the row comes from. */
    source: string;
    /** Unique across databases (ids and names repeat between files). */
    rowKey: string;
};

export function sourcedKey(source: string, id: string | number) {
    return `${source}\u0000${id}`;
}

/**
 * Compares two sort values the way the database orders them: missing values
 * (null/undefined) last in both directions.
 */
export function compareNullable(
    a: string | number | null | undefined,
    b: string | number | null | undefined,
    desc: boolean,
): number {
    const aMissing = a === null || a === undefined;
    const bMissing = b === null || b === undefined;
    if (aMissing || bMissing) return aMissing === bMissing ? 0 : aMissing ? 1 : -1;
    const order = a < b ? -1 : a > b ? 1 : 0;
    return desc && order !== 0 ? -order : order;
}

/**
 * Merges lists that are each already sorted (one per database) and returns
 * the items at merged positions `offset .. offset + size`.
 *
 * Each list's own order is kept as is, so it doesn't matter if `compare`
 * can't tell two rows of the same list apart. Between lists, ties go to the
 * earlier list. A list only needs its first `offset + size` items.
 */
export function mergeSortedPage<T>(
    lists: T[][],
    compare: (a: T, b: T) => number,
    offset: number,
    size: number,
): { item: T; list: number }[] {
    const heads = lists.map(() => 0);
    const page: { item: T; list: number }[] = [];
    let position = 0;
    while (page.length < size) {
        let best = -1;
        for (let i = 0; i < lists.length; i++) {
            if (heads[i] >= lists[i].length) continue;
            if (best === -1 || compare(lists[i][heads[i]], lists[best][heads[best]]) < 0) best = i;
        }
        if (best === -1) break;
        if (position >= offset) page.push({ item: lists[best][heads[best]], list: best });
        heads[best]++;
        position++;
    }
    return page;
}

/**
 * One page of rows from several databases, sorted as a single list.
 * `fetchTop(file, limit)` must return that database's first `limit` matching
 * rows in a stable order, plus its total match count.
 */
export async function queryMergedPage<T>({
    files,
    page,
    pageSize,
    fetchTop,
    compare,
    keyOf,
}: {
    files: string[];
    page: number;
    pageSize: number;
    fetchTop: (file: string, limit: number) => Promise<QueryResponse<T[]>>;
    compare: (a: T, b: T) => number;
    keyOf: (row: T) => string | number;
}): Promise<QueryResponse<Sourced<T>[]>> {
    const offset = (Math.max(1, page) - 1) * pageSize;
    const results = await Promise.all(files.map((file) => fetchTop(file, offset + pageSize)));
    const merged = mergeSortedPage(
        results.map((r) => r.data),
        compare,
        offset,
        pageSize,
    );
    const counts = results.map((r) => r.count);
    return {
        data: merged.map(({ item, list }) => ({
            ...item,
            source: files[list],
            rowKey: sourcedKey(files[list], keyOf(item)),
        })),
        count: counts.some((c) => c === null)
            ? null
            : counts.reduce<number>((a, c) => a + (c ?? 0), 0),
    };
}
