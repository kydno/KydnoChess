// Desktop-only plugins with no browser equivalent.

// plugin-updater
export async function check(_opts?: unknown) {
    return null;
}

// plugin-process
export async function exit(_code?: number) {
    window.close();
}
export async function relaunch() {
    location.reload();
}

// plugin-deep-link
export async function getCurrent(): Promise<string[] | null> {
    return null;
}
export async function onOpenUrl(_cb: (urls: string[]) => void): Promise<() => void> {
    return () => {};
}

// plugin-cli
export async function getMatches() {
    return { args: { file: { value: null, occurrences: 0 } }, subcommand: null };
}
