const wrap =
    (fn: (...a: unknown[]) => void) =>
    async (message: string, ..._rest: unknown[]): Promise<void> => {
        fn(message);
    };
export const trace = wrap(console.debug);
export const debug = wrap(console.debug);
export const info = wrap(console.info);
export const warn = wrap(console.warn);
export const error = wrap(console.error);
export async function attachConsole(): Promise<() => void> {
    return () => {};
}
export async function attachLogger(): Promise<() => void> {
    return () => {};
}
