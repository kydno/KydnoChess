// Route Tauri's CORS-free fetch through the local backend proxy.
export async function fetch(
    input: URL | Request | string,
    init?: RequestInit & Record<string, unknown>,
) {
    // Read User-Agent from the caller's headers before the browser drops it.
    const userAgent = new Headers(init?.headers).get("user-agent");
    const req = new Request(input, init);
    const headers = new Headers(req.headers);
    headers.delete("user-agent");
    if (userAgent) headers.set("x-proxy-user-agent", userAgent);
    headers.set("x-kydnochess", "1");
    const hasBody = req.method !== "GET" && req.method !== "HEAD";
    // The target goes in the query string so each URL is a distinct request to
    // the browser, and caching is off (Tauri's native fetch doesn't cache).
    return window.fetch(`/api/proxy?url=${encodeURIComponent(req.url)}`, {
        method: req.method,
        headers,
        cache: "no-store",
        body: hasBody ? await req.arrayBuffer() : undefined,
        signal: init?.signal ?? undefined,
    });
}
