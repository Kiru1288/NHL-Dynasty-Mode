/* A man without a photo. His head is the average of real faces moved along the ways real faces differ, picked
   by his own number, so he is always the same man; skin, haircut and beard are the ones the game gave him. */

const mix = (a, b, k) => { const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); const x = p(a); const y = p(b); return `#${x.map((v, i) => Math.round(v + (y[i] - v) * k).toString(16).padStart(2, "0")).join("")}`; };

/** traits = faceTraits(player); skin and hair are colours. */
export function paintFace(traits, skin, hair) {
  const seed = (Number(traits.seed) >>> 0) || 7;
  const warm = ["#d9a07a", "#c98f78", "#e0b48c", "#b9866a"][seed % 4];
  return { skin: mix(skin, warm, 0.1 + ((seed >> 3) % 5) * 0.02), hair: traits.beard === "grey_beard" ? mix(hair, "#8d8a88", 0.45) : hair, traits: { ...traits, line: 0.78 + ((seed >> 5) % 7) * 0.03 }, seed };
}
