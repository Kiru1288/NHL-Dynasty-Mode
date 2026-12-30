/* eslint-disable no-restricted-globals */
import { madeFace, people } from "./people";
import { readFace } from "./facePhoto";
import { headOf, shirtOf } from "./studio";

/* Draws faces away from the page, so nothing stutters while they are made. */
self.onmessage = async ({ data: { job, who, kit, head, size, base } }) => {
  try {
    if (!who) { await people(); headOf(madeFace({ id: "warm", age: 25 }), 64); shirtOf({}, 64); self.postMessage({ job }); return; }     // getting ready, before anybody asks
    let man = head ? await createImageBitmap(head) : null; let made = null;
    if (!man) { const photo = who.url ? await readFace(who.url, base) : null; if (!photo) await people(); man = headOf(photo || madeFace(who), size); made = await man.convertToBlob({ type: "image/webp", quality: 0.92 }); }
    if (!kit) { self.postMessage({ job, made, done: made || head }); return; }     // just the head, for the men on the ice
    const out = new OffscreenCanvas(size, size); const x = out.getContext("2d"); x.drawImage(shirtOf(kit, size), 0, 0); x.drawImage(man, 0, 0, size, size);
    self.postMessage({ job, made, done: await out.convertToBlob({ type: "image/webp", quality: 0.9 }) });
  } catch (e) { self.postMessage({ job, error: String(e?.message || e) }); }
};
