/* A drawing surface that works on the page and in a background worker. */
export function sheet(w, h, paint) {
  const c = typeof document === "undefined" ? new OffscreenCanvas(w, h) : document.createElement("canvas");
  c.width = w; c.height = h;
  if (paint) paint(c.getContext("2d"), w, h);
  return c;
}
