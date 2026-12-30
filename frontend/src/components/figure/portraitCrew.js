/* Only loaded where the browser can draw off the page (see utils/madePortrait.js). */
export const hire = () => new Worker(new URL("./portrait.worker.js", import.meta.url));
