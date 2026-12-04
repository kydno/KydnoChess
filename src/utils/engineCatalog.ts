/**
 * Extra engines for Engines → Add → Download, merged with the list from
 * encroissant.org (see useDefaultEngines in ./engines.ts).
 *
 * Every entry is a free, open-source UCI engine whose official GitHub release
 * ships a ready-to-run binary. All URLs below are release assets checked with the
 * GitHub releases API (asset name and byte size) and a HEAD request on
 * 2026-12-03. Only raw executables are listed (plus Stockfish's official
 * archives, whose layout the remote list already uses), so the existing installer
 * works unchanged: a raw binary is saved under its own file name in the engines
 * folder, so `path` is just that file name.
 *
 * Left out on purpose: engines without an official binary for any of these
 * platforms (Ethereal, Minic), releases that only ship archives or disk images we
 * can't map without downloading them (Igel, Arasan, Dumb), proprietary engines
 * (Torch), and Lc0 (no macOS binary; the remote list covers Windows, and it needs
 * a separate network file).
 *
 * ## Elo
 *
 * Approximate CCRL 40/15 ratings (computerchess.org.uk/4040, read 2026-12-03),
 * the same scale as the remote Stockfish card. Where an engine has several
 * entries we use its best listed one, which is mostly the 4CPU entry; Avalanche
 * and Patricia only have 1CPU entries. Where the rated version differs from the
 * one offered here the nearest rated version is used: PlentyChess 7.0.0 for 8.0.0,
 * Alexandria 9.0.0 for 9.1.0, Clover 9.0 for 9.1. Treat them as rough guides.
 *
 * ## Platform keys
 *
 * The remote list is keyed by `os` and `bmi2`; this one also has an optional
 * `arch` ("aarch64" | "x86_64") because macOS and Linux run on both. A variant
 * without `bmi2` fits every CPU of that os/arch; with `bmi2: true` it needs an
 * AVX2/BMI2-class x86 CPU, and `bmi2: false` is the fallback build for older
 * ones. Windows variants carry no `arch`, like the remote list (Windows on Arm
 * runs x64 binaries).
 *
 * This module is pure (no Tauri, no React) so it can be unit-tested directly.
 */

export type CatalogOs = "macos" | "windows" | "linux";
export type CatalogArch = "aarch64" | "x86_64";

/** One installable build, in the same shape as the encroissant.org list. */
export type DownloadableEngine = {
    name: string;
    version: string;
    os: string;
    bmi2?: boolean;
    arch?: CatalogArch;
    image?: string | null;
    downloadLink: string;
    /** Path of the engine binary relative to the engines folder after install. */
    path: string;
    elo?: number | null;
    downloadSize?: number | null;
};

type Variant = {
    os: CatalogOs;
    arch?: CatalogArch;
    bmi2?: boolean;
    /** Release asset file name. */
    asset: string;
    /** Asset size in bytes (from the GitHub API). */
    size: number;
    /** Binary path inside the engines folder; defaults to the asset name. */
    path?: string;
};

type CatalogEngine = {
    name: string;
    version: string;
    elo: number;
    /** GitHub "owner/repo" and release tag; assets live at the standard download URL. */
    repo: string;
    tag: string;
    image?: string;
    variants: Variant[];
};

const STOCKFISH_IMAGE = "https://upload.wikimedia.org/wikipedia/commons/3/3a/NewLogoSF.png";

/** Builds the x86 pair: an AVX2/BMI2 build and an optional fallback build. */
function x86(os: CatalogOs, fast: [string, number], fallback?: [string, number]): Variant[] {
    const arch: CatalogArch | undefined = os === "windows" ? undefined : "x86_64";
    const out: Variant[] = [{ os, arch, bmi2: true, asset: fast[0], size: fast[1] }];
    if (fallback) out.push({ os, arch, bmi2: false, asset: fallback[0], size: fallback[1] });
    return out;
}

export const ENGINE_CATALOG: readonly CatalogEngine[] = [
    {
        // Same builds as the remote list (which wins when it loads); kept here so
        // Stockfish can still be installed when encroissant.org is unreachable.
        name: "Stockfish",
        version: "19",
        elo: 3635,
        repo: "official-stockfish/Stockfish",
        tag: "sf_19",
        image: STOCKFISH_IMAGE,
        variants: [
            {
                os: "macos",
                asset: "stockfish-macos-universal.tar.gz",
                size: 82323876,
                path: "stockfish/stockfish-macos-universal",
            },
            {
                os: "windows",
                asset: "stockfish-windows-x86-64-universal.zip",
                size: 81431614,
                path: "stockfish/stockfish-windows-x86-64-universal.exe",
            },
            {
                os: "linux",
                arch: "x86_64",
                asset: "stockfish-linux-x86-64-universal.tar.gz",
                size: 81388977,
                path: "stockfish/stockfish-linux-x86-64-universal",
            },
        ],
    },
    {
        name: "Reckless",
        version: "0.9.0",
        elo: 3644,
        repo: "codedeliveryservice/Reckless",
        tag: "v0.9.0",
        variants: [
            // Built on GitHub's macos-latest (Apple Silicon) runner with target-cpu=native.
            { os: "macos", arch: "aarch64", asset: "reckless-macos", size: 65329264 },
            ...x86(
                "windows",
                ["reckless-windows-avx2.exe", 64664576],
                ["reckless-windows-generic.exe", 64625664],
            ),
            ...x86(
                "linux",
                ["reckless-linux-avx2", 65004440],
                ["reckless-linux-generic", 64964984],
            ),
        ],
    },
    {
        name: "PlentyChess",
        version: "8.0.0",
        elo: 3642,
        repo: "Yoshie2000/PlentyChess",
        tag: "b-v8.0.0",
        variants: [
            { os: "macos", arch: "aarch64", asset: "PlentyChess-8.0.0-macos-neon", size: 53909160 },
            { os: "linux", arch: "aarch64", asset: "PlentyChess-8.0.0-linux-neon", size: 53519432 },
            ...x86(
                "windows",
                ["PlentyChess-8.0.0-windows-avx2.exe", 53943296],
                ["PlentyChess-8.0.0-windows-generic.exe", 55205376],
            ),
            ...x86(
                "linux",
                ["PlentyChess-8.0.0-linux-avx2", 53608928],
                ["PlentyChess-8.0.0-linux-generic", 53545768],
            ),
        ],
    },
    {
        name: "Integral",
        version: "8",
        elo: 3637,
        repo: "aronpetko/integral",
        tag: "v8",
        variants: x86(
            "windows",
            ["integral_avx2.exe", 64962406],
            ["integral_sse41_popcnt.exe", 64935427],
        ),
    },
    {
        name: "Obsidian",
        version: "16.0",
        elo: 3636,
        repo: "gab8192/Obsidian",
        tag: "v16.0",
        variants: x86("windows", ["Obsidian160-avx2.exe", 32239104]),
    },
    {
        name: "Alexandria",
        version: "9.1.0",
        elo: 3634,
        repo: "PGG106/Alexandria",
        tag: "v9.1.0",
        variants: x86("windows", ["Alexandria-9.1.0-avx2.exe", 41060319]),
    },
    {
        name: "Stormphrax",
        version: "8.0.0",
        elo: 3634,
        repo: "Ciekce/Stormphrax",
        tag: "v8.0.0",
        variants: [
            { os: "macos", arch: "aarch64", asset: "stormphrax-8.0.0-apple-m1", size: 57057112 },
            ...x86("windows", ["stormphrax-8.0.0-avx2-bmi2.exe", 57000448]),
            ...x86("linux", ["stormphrax-8.0.0-avx2-bmi2", 56785872]),
        ],
    },
    {
        name: "Viridithas",
        version: "20.0.0",
        elo: 3632,
        repo: "cosmobobak/viridithas",
        tag: "v20.0.0",
        variants: [
            { os: "macos", arch: "aarch64", asset: "viridithas-20-macos-aarch64", size: 56911872 },
            {
                os: "linux",
                arch: "aarch64",
                asset: "viridithas-20-linux-aarch64-generic",
                size: 56430832,
            },
            ...x86("windows", ["viridithas-20-win-x86-64-v3.exe", 56549376]),
            ...x86("linux", ["viridithas-20-linux-x86-64-v3", 57800608]),
        ],
    },
    {
        name: "Caissa",
        version: "2.0",
        elo: 3631,
        repo: "Witek902/Caissa",
        tag: "2.0",
        variants: x86(
            "windows",
            ["caissa-2.0-x64-avx2.exe", 79174005],
            ["caissa-2.0-x64-sse4-popcnt.exe", 79563350],
        ),
    },
    {
        name: "Berserk",
        version: "14",
        elo: 3627,
        repo: "jhonnold/berserk",
        tag: "14",
        variants: x86(
            "windows",
            ["berserk-14-avx2.exe", 26567470],
            ["berserk-14-x86-64.exe", 26537708],
        ),
    },
    {
        name: "Halogen",
        version: "16",
        elo: 3625,
        repo: "KierenP/Halogen",
        tag: "v16",
        variants: [
            // Every Apple Silicon chip (M1 and later) has the dot-product extension.
            {
                os: "macos",
                arch: "aarch64",
                asset: "Halogen-16.0.0-macos-arm64-neon-dotprod",
                size: 19736680,
            },
            ...x86(
                "macos",
                ["Halogen-16.0.0-macos-x86_64-avx2", 19615008],
                ["Halogen-16.0.0-macos-x86_64-legacy", 19575352],
            ),
            ...x86(
                "windows",
                ["Halogen-16.0.0-windows-x86_64-avx2.exe", 22377462],
                ["Halogen-16.0.0-windows-x86_64-legacy.exe", 22356334],
            ),
            ...x86(
                "linux",
                ["Halogen-16.0.0-linux-x86_64-avx2", 26546464],
                ["Halogen-16.0.0-linux-x86_64-legacy", 26288336],
            ),
        ],
    },
    {
        name: "Quanticade",
        version: "Cronus 3.0",
        elo: 3622,
        repo: "Quanticade/Quanticade",
        tag: "Cronus-3.0",
        variants: [
            ...x86("windows", ["Quanticade-Windows-clang-x86-64-bmi2.exe", 62774784]),
            ...x86("linux", ["Quanticade-Linux-gcc-x86-64-bmi2", 62867248]),
        ],
    },
    {
        name: "Clover",
        version: "9.1",
        elo: 3620,
        repo: "lucametehau/CloverEngine",
        tag: "v9.1",
        variants: x86(
            "windows",
            ["Clover.9.1-avx2.exe", 19063392],
            ["Clover.9.1-old.exe", 19047928],
        ),
    },
    {
        name: "Seer",
        version: "2.8.0",
        elo: 3584,
        repo: "connormcmonigle/seer-nnue",
        tag: "v2.8.0",
        variants: x86(
            "windows",
            ["seer_v2.8_x64_avx2_popcnt.exe", 81358922],
            ["seer_v2.8_x64_ssse3_nopopcnt.exe", 81323089],
        ),
    },
    {
        name: "Velvet",
        version: "8.1.1",
        elo: 3577,
        repo: "mhonert/velvet-chess",
        tag: "v8.1.1",
        variants: [
            {
                os: "macos",
                arch: "aarch64",
                asset: "velvet-v8.1.1-macOS-apple-silicon",
                size: 51663480,
            },
            ...x86(
                "macos",
                ["velvet-v8.1.1-macOS-x86_64-avx2", 51331056],
                ["velvet-v8.1.1-macOS-x86_64-nopopcnt", 51329912],
            ),
            ...x86(
                "windows",
                ["velvet-v8.1.1-x86_64-avx2.exe", 51263488],
                ["velvet-v8.1.1-x86_64-nopopcnt.exe", 51271680],
            ),
            ...x86(
                "linux",
                ["velvet-v8.1.1-x86_64-avx2", 51512480],
                ["velvet-v8.1.1-x86_64-nopopcnt", 51507432],
            ),
        ],
    },
    {
        name: "Koivisto",
        version: "9.0",
        elo: 3560,
        repo: "Luecx/Koivisto",
        tag: "v9.0",
        variants: [
            ...x86(
                "windows",
                ["Koivisto_9.0-windows-avx2-pgo.exe", 15685147],
                ["Koivisto_9.0-windows-sse2-pgo.exe", 15683611],
            ),
            ...x86(
                "linux",
                ["Koivisto_9.0-linux-avx2-pgo", 17880248],
                ["Koivisto_9.0-linux-sse2-pgo", 17876152],
            ),
        ],
    },
    {
        name: "Avalanche",
        version: "5.0.0",
        elo: 3537,
        repo: "SnowballSH/Avalanche",
        tag: "v5.0.0",
        variants: [
            {
                os: "macos",
                arch: "aarch64",
                asset: "Avalanche-5.0.0-aarch64-macos",
                size: 26263792,
            },
            {
                os: "linux",
                arch: "aarch64",
                asset: "Avalanche-5.0.0-aarch64-linux",
                size: 26332488,
            },
            ...x86("macos", ["Avalanche-5.0.0-x86_64-macos-v3", 26274747]),
            ...x86("windows", ["Avalanche-5.0.0-x86_64-windows-v3.exe", 26657792]),
            ...x86("linux", ["Avalanche-5.0.0-x86_64-linux-v3", 26458536]),
        ],
    },
    {
        name: "Black Marlin",
        version: "9.0",
        elo: 3526,
        repo: "jnlt3/blackmarlin",
        tag: "9.0",
        variants: [
            ...x86(
                "windows",
                ["blackmarlin-windows-x86-64-v3.exe", 30592512],
                ["blackmarlin-windows-x86-64.exe", 30598144],
            ),
            ...x86(
                "linux",
                ["blackmarlin-linux-x86-64-v3", 32416120],
                ["blackmarlin-linux-x86-64", 32420512],
            ),
        ],
    },
    {
        // Aggressive engine with a human-like "Skill_Level" (1–20) option,
        // handy for practice games.
        name: "Patricia",
        version: "5.1",
        elo: 3489,
        repo: "Adam-Kulju/Patricia",
        tag: "5.1",
        variants: [
            ...x86("windows", ["patricia_v3.exe", 5347840], ["patricia_v2.exe", 5342208]),
            ...x86("linux", ["patricia_v3", 5014720], ["patricia_v2", 5006464]),
        ],
    },
    {
        name: "Sirius",
        version: "9.0",
        elo: 3486,
        repo: "mcthouacbb/Sirius",
        tag: "v9.0",
        variants: [
            ...x86(
                "windows",
                ["sirius-9.0-windows-x86-64-v3.exe", 549888],
                ["sirius-9.0-windows-x86-64-v1.exe", 559104],
            ),
            ...x86(
                "linux",
                ["sirius-9.0-linux-x86-64-v3", 215256],
                ["sirius-9.0-linux-x86-64-v1", 219352],
            ),
        ],
    },
    {
        name: "Akimbo",
        version: "1.0.0",
        elo: 3473,
        repo: "jw1912/akimbo",
        tag: "v1.0.0",
        variants: [
            ...x86("windows", ["akimbo-1.0.0-avx2.exe", 6656512], ["akimbo-1.0.0.exe", 6657536]),
            ...x86("linux", ["akimbo-1.0.0-avx2", 6823040], ["akimbo-1.0.0", 6818944]),
        ],
    },
];

export function assetUrl(repo: string, tag: string, asset: string): string {
    return `https://github.com/${repo}/releases/download/${tag}/${asset}`;
}

function fits(v: Variant, os: string, arch: string | undefined, bmi2: boolean): boolean {
    if (v.os !== os) return false;
    if (v.arch && v.arch !== arch) return false;
    if (v.bmi2 !== undefined && v.bmi2 !== bmi2) return false;
    return true;
}

/** The catalog's builds for this machine: at most one per engine. */
export function localEngineCatalog(
    os: string,
    arch: string | undefined,
    bmi2: boolean,
): DownloadableEngine[] {
    const out: DownloadableEngine[] = [];
    for (const e of ENGINE_CATALOG) {
        const v = e.variants.find((v) => fits(v, os, arch, bmi2));
        if (!v) continue;
        out.push({
            name: e.name,
            version: e.version,
            os: v.os,
            bmi2,
            ...(v.arch ? { arch: v.arch } : {}),
            image: e.image ?? null,
            downloadLink: assetUrl(e.repo, e.tag, v.asset),
            path: v.path ?? v.asset,
            elo: e.elo,
            downloadSize: v.size,
        });
    }
    return out;
}

const nameKey = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, "");

export function isStockfishName(name: string | null | undefined): boolean {
    return !!name && /stockfish/i.test(name) && !/fairy/i.test(name);
}

/**
 * Remote list first (it wins for an engine both lists have, matched by name),
 * then the local catalog; Stockfish (the default engine) is pinned first and the
 * rest sorted by Elo, highest first.
 */
export function mergeEngineLists<T extends { name: string; elo?: number | null }>(
    remote: readonly T[],
    local: readonly T[],
): T[] {
    const seen = new Set<string>();
    const merged: T[] = [];
    for (const e of [...remote, ...local]) {
        const key = nameKey(e.name);
        if (seen.has(key)) continue;
        seen.add(key);
        merged.push(e);
    }
    return merged
        .map((e, i) => ({ e, i }))
        .sort((a, b) => {
            const sa = isStockfishName(a.e.name) ? 1 : 0;
            const sb = isStockfishName(b.e.name) ? 1 : 0;
            if (sa !== sb) return sb - sa;
            const d = (b.e.elo ?? 0) - (a.e.elo ?? 0);
            return d !== 0 ? d : a.i - b.i;
        })
        .map(({ e }) => e);
}
