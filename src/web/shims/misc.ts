// Desktop-only plugins with no browser equivalent.

// plugin-process
export async function exit(_code?: number) {
    window.close();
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
