import { post, postRaw, rawFileUrl } from "../backend";
import { BaseDirectory, baseDirPath } from "./path";

export { BaseDirectory };

export interface DirEntry {
    name: string;
    isDirectory: boolean;
    isFile: boolean;
    isSymlink: boolean;
}

type BaseOpts = { baseDir?: BaseDirectory };

// Tauri runs plugin-fs calls in the order they're issued, and app code relies on
// that (e.g. truncate a file, then append to it without awaiting). Separate HTTP
// requests can finish out of order, so mutations go through one ordered queue.
let writeQueue: Promise<unknown> = Promise.resolve();
function ordered<T>(op: () => Promise<T>): Promise<T> {
    const run = writeQueue.then(op, op);
    writeQueue = run.catch(() => undefined);
    return run;
}

function full(path: string | URL, opts?: BaseOpts): string {
    const p = path instanceof URL ? decodeURIComponent(path.pathname) : path;
    if (opts?.baseDir === undefined || p.startsWith("/")) return p;
    return `${baseDirPath(opts.baseDir)}/${p}`;
}

export async function exists(path: string | URL, opts?: BaseOpts): Promise<boolean> {
    return post<boolean>("/fs/exists", { path: full(path, opts) });
}

export async function mkdir(path: string | URL, opts?: BaseOpts & { recursive?: boolean }) {
    await ordered(() =>
        post("/fs/mkdir", { path: full(path, opts), recursive: opts?.recursive ?? false }),
    );
}

export async function readDir(path: string | URL, opts?: BaseOpts): Promise<DirEntry[]> {
    return post<DirEntry[]>("/fs/readDir", { path: full(path, opts) });
}

export async function readTextFile(path: string | URL, opts?: BaseOpts): Promise<string> {
    return post<string>("/fs/readTextFile", { path: full(path, opts) });
}

export async function readFile(path: string | URL, opts?: BaseOpts): Promise<Uint8Array> {
    const res = await fetch(rawFileUrl(full(path, opts)));
    if (!res.ok) throw await res.text();
    return new Uint8Array(await res.arrayBuffer());
}

export async function writeTextFile(
    path: string | URL,
    contents: string,
    opts?: BaseOpts & { append?: boolean },
) {
    await ordered(() =>
        post("/fs/writeTextFile", {
            path: full(path, opts),
            contents,
            append: opts?.append ?? false,
        }),
    );
}

export async function writeFile(
    path: string | URL,
    data: Uint8Array | ReadableStream<Uint8Array>,
    opts?: BaseOpts & { append?: boolean },
) {
    const body =
        data instanceof Uint8Array ? data : new Uint8Array(await new Response(data).arrayBuffer());
    const q = `path=${encodeURIComponent(full(path, opts))}${opts?.append ? "&append=true" : ""}`;
    await ordered(() => postRaw(`/fs/write?${q}`, body as BodyInit));
}

export async function rename(
    oldPath: string | URL,
    newPath: string | URL,
    opts?: { oldPathBaseDir?: BaseDirectory; newPathBaseDir?: BaseDirectory },
) {
    await ordered(() =>
        post("/fs/rename", {
            from: full(oldPath, { baseDir: opts?.oldPathBaseDir }),
            to: full(newPath, { baseDir: opts?.newPathBaseDir }),
        }),
    );
}

export async function copyFile(
    fromPath: string | URL,
    toPath: string | URL,
    opts?: { fromPathBaseDir?: BaseDirectory; toPathBaseDir?: BaseDirectory },
) {
    await ordered(() =>
        post("/fs/copyFile", {
            from: full(fromPath, { baseDir: opts?.fromPathBaseDir }),
            to: full(toPath, { baseDir: opts?.toPathBaseDir }),
        }),
    );
}

export async function remove(path: string | URL, opts?: BaseOpts & { recursive?: boolean }) {
    await ordered(() =>
        post("/fs/remove", { path: full(path, opts), recursive: opts?.recursive ?? false }),
    );
}

export async function stat(path: string | URL, opts?: BaseOpts) {
    const s = await post<{
        isFile: boolean;
        isDirectory: boolean;
        isSymlink: boolean;
        size: number;
        mtime: number | null;
        atime: number | null;
        birthtime: number | null;
        readonly: boolean;
    }>("/fs/stat", { path: full(path, opts) });
    const d = (v: number | null) => (v == null ? null : new Date(v));
    return { ...s, mtime: d(s.mtime), atime: d(s.atime), birthtime: d(s.birthtime) };
}
