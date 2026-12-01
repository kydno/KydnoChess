/** Fired on `window` when the browser port's backend connection comes back after dropping.
 * Kept apart from ./backend so desktop code can import it without connecting. */
export const RECONNECTED_EVENT = "kydnochess:backend-reconnected";
