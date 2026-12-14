/** Resolves after `ms` milliseconds (to undefined, so it can bound a Promise.race). */
export const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
