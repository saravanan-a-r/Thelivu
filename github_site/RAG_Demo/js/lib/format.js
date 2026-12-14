// How sizes and durations are written on the page.

/** "4.2 MB" below 10 MB, "395 MB" above. */
export const megabytes = (bytes) => `${(bytes / 1e6).toFixed(bytes < 10e6 ? 1 : 0)} MB`;

/** "3.2 ms" below 10 ms, "417 ms" below a second, "1.5 s" above. */
export const seconds = (ms) => (ms < 1000 ? `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);
