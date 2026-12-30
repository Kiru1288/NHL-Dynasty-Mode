/**
 * Live 3D uniform preview on the same React Three Fiber + drei stack as the office hub.
 *
 * Cost model: one low-poly jersey (shared geometries), one torso + one sleeve canvas
 * texture redrawn only when the uniform config changes (old textures disposed), and
 * frameloop="demand" so the GPU renders only on a change or while the user drags.
 * Unmounting the Canvas releases the WebGL context; nothing keeps running off-screen.
 *
 * Picking (from the 3D-Modeler scene): hover a panel to light it up with a label, click
 * to pick it for painting (onPickRegion gets the uniform field: body, shoulder, sleeve,
 * stripe_color, collar_color, number_color, name_color). Orbit is damped, the jersey
 * casts a soft contact shadow, and "pixel" renders at low resolution for the retro look.
 */
import React, { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { ContactShadows, Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { FONT_FAMILY, crestToSvgString } from "./crest";
import { sleeveYokeReach } from "./jerseyKits";

const TEX_W = 1024;
const TEX_H = 768;
// Cylinder seam sits on the left side: u=0.25 is the chest, u=0.75 the back.
const FRONT_X = TEX_W * 0.25;
const BACK_X = TEX_W * 0.75;
// The canvases are painted at twice the layout size so numbers, crests and stripes stay crisp.
const TEX_SCALE = 2;
const SLEEVE_W = 512;
const SLEEVE_H = 256;

function stripeBands(kind) {
  switch (kind) {
    case "single": return [[0, 0.07]];
    case "double": return [[0, 0.045], [0.07, 0.045]];
    case "triple": return [[0, 0.035], [0.055, 0.035], [0.11, 0.035]];
    case "heritage": return [[0, 0.03], [0.045, 0.07], [0.13, 0.03]];
    case "split": return [[0, 0.09]];
    default: return [];
  }
}

function drawStripes(ctx, u, y0, h, w) {
  const bands = stripeBands(u.stripe);
  bands.forEach(([off, size], i) => {
    ctx.fillStyle = u.stripe === "heritage" && i !== 1 ? u.stripe_accent : u.stripe_color;
    ctx.fillRect(0, y0 + off * h, w, size * h);
    if (u.stripe === "split") {
      ctx.fillStyle = u.stripe_accent;
      ctx.fillRect(0, y0 + off * h + size * h * 0.42, w, size * h * 0.16);
    }
  });
}

export const REGION_LABEL = {
  body: "Body", shoulder: "Shoulder yoke", sleeve: "Sleeves", sleeve2: "Left sleeve", cuff_color: "Cuffs", hem_color: "Hem", side_panel_color: "Side panels", stripe_color: "Stripes", collar_color: "Collar & trim",
  number_color: "Numbers", name_color: "Nameplate", pattern_color: "Pattern",
};

/** Body pattern over the base colour (pinstripe, chevron, pixel, diagonal, gradient). */
export function drawPattern(ctx, u, w, h) {
  const kind = u.pattern || "none";
  if (kind === "none") return;
  const A = Math.max(0.1, Math.min(1, Number(u.pattern_opacity ?? 1)));
  const C2 = /^#[0-9a-f]{6}$/i.test(String(u.pattern_color2 || "")) ? u.pattern_color2 : null;
  ctx.save();
  ctx.fillStyle = u.pattern_color || u.stripe_accent || "#ffffff";
  ctx.strokeStyle = u.pattern_color || u.stripe_accent || "#ffffff";
  if (kind === "pinstripe") {
    ctx.globalAlpha = A * (0.55);
    for (let x = 0; x < w; x += w / 48) ctx.fillRect(x, 0, Math.max(2, w / 520), h);
  } else if (kind === "chevron") {
    ctx.globalAlpha = A * (0.9);
    ctx.lineWidth = h * 0.035;
    ctx.beginPath();
    for (let x = 0; x <= w; x += w / 8) {
      ctx.moveTo(x - w / 16, h * 0.5);
      ctx.lineTo(x, h * 0.58);
      ctx.lineTo(x + w / 16, h * 0.5);
    }
    ctx.stroke();
  } else if (kind === "pixel") {
    // Stepped pixel sash: the Double Dash look, chunky squares rising across the chest.
    const cell = Math.round(w / 40);
    ctx.globalAlpha = A * (0.85);
    for (let i = 0; i < 40; i += 1) {
      const y0 = h * 0.62 - i * cell * 0.55;
      for (let j = 0; j < 3; j += 1) ctx.fillRect(i * cell, Math.round((y0 + j * cell) / cell) * cell, cell - 1, cell - 1);
    }
  } else if (kind === "diagonal") {
    ctx.globalAlpha = A * (0.9);
    ctx.beginPath();
    ctx.moveTo(0, h * 0.7);
    ctx.lineTo(w, h * 0.25);
    ctx.lineTo(w, h * 0.33);
    ctx.lineTo(0, h * 0.78);
    ctx.closePath();
    ctx.fill();
  } else if (kind === "hoops") {
    ctx.globalAlpha = A * (0.95);
    for (let y = h * 0.22; y < h * 0.72; y += h * 0.12) ctx.fillRect(0, y, w, h * 0.05);
  } else if (kind === "checker") {
    const cell = w / 32;
    ctx.globalAlpha = A * (0.5);
    for (let y = 0; y < h; y += cell) for (let x = 0; x < w; x += cell) {
      const odd = (Math.round(x / cell) + Math.round(y / cell)) % 2;
      if (odd || C2) {
        ctx.fillStyle = odd ? (u.pattern_color || u.stripe_accent || "#ffffff") : C2;
        ctx.fillRect(x, y, cell, cell);
      }
    }
  } else if (kind === "dots") {
    ctx.globalAlpha = A * (0.55);
    const step = w / 40;
    for (let y = h * 0.3; y < h; y += step) for (let x = 0; x < w; x += step) {
      const r = step * 0.42 * Math.min(1, (y - h * 0.3) / (h * 0.5));
      if (r > 0.6) { ctx.beginPath(); ctx.arc(x + step / 2, y, r, 0, Math.PI * 2); ctx.fill(); }
    }
  } else if (kind === "camo") {
    // Pixel camo: blocky splotches in the pattern colour and a darker shade of it.
    let seed = 7;
    const r = () => { seed = (seed * 9301 + 49297) % 233280; return seed / 233280; };
    const cell = w / 48;
    for (let i = 0; i < 260; i += 1) {
      ctx.globalAlpha = A * (i % 3 ? 0.55 : 0.3);
      ctx.fillStyle = C2 && i % 2 ? C2 : (u.pattern_color || u.stripe_accent || "#ffffff");
      const x = Math.floor(r() * 48) * cell; const y = Math.floor(r() * (h / cell)) * cell;
      ctx.fillRect(x, y, cell * (1 + Math.floor(r() * 3)), cell * (1 + Math.floor(r() * 2)));
    }
  } else if (kind === "waves") {
    ctx.globalAlpha = A * (0.8);
    ctx.lineWidth = h * 0.022;
    for (let k = 0; k < 3; k += 1) {
      ctx.beginPath();
      for (let x = 0; x <= w; x += 8) ctx.lineTo(x, h * (0.48 + k * 0.07) + Math.sin(x / w * Math.PI * 8) * h * 0.02);
      ctx.stroke();
    }
  } else if (kind === "sash") {
    ctx.globalAlpha = A * (0.95);
    for (const cx of [FRONT_X, BACK_X]) {
      ctx.beginPath();
      ctx.moveTo(cx - w * 0.16, h * 0.16);
      ctx.lineTo(cx - w * 0.1, h * 0.16);
      ctx.lineTo(cx + w * 0.16, h * 0.74);
      ctx.lineTo(cx + w * 0.1, h * 0.74);
      ctx.closePath();
      ctx.fill();
    }
  } else if (kind === "split") {
    ctx.globalAlpha = A * (1);
    ctx.fillRect(FRONT_X, 0, w * 0.5, h);
  } else if (kind === "stars" && w === TEX_W) {
    // same spots as the flat template, on the front and the back; detached stars are skipped
    ctx.globalAlpha = A * (0.8);
    const skip = new Set(u.pattern_skip || []);
    const p = starPath(10 * FLAT_K);
    for (const view of ["front", "back"]) STAR_SPOTS.forEach(([x, y], i) => {
      if (skip.has(i)) return;
      ctx.save();
      ctx.translate(torsoX(view, x), flatY(y));
      ctx.fill(p);
      ctx.restore();
    });
  } else if (kind === "stars") {
    ctx.globalAlpha = A * (0.75);
    let seed = 3;
    const r = () => { seed = (seed * 9301 + 49297) % 233280; return seed / 233280; };
    for (let i = 0; i < 70; i += 1) {
      const x = r() * w; const y = h * 0.2 + r() * h * 0.55; const sz = 6 + r() * 10;
      ctx.beginPath();
      for (let k = 0; k < 10; k += 1) { const rr = k % 2 ? sz * 0.42 : sz; const a = (Math.PI * k) / 5 - Math.PI / 2; ctx.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr); }
      ctx.closePath();
      ctx.fill();
    }
  } else if (kind === "gradient") {
    const dir = u.gradient_dir || "down";
    const g = dir === "up" ? ctx.createLinearGradient(0, h * 0.65, 0, 0) : dir === "across" ? ctx.createLinearGradient(0, 0, w * 0.5, 0)
      : dir === "diagonal" ? ctx.createLinearGradient(0, 0, w * 0.5, h) : ctx.createLinearGradient(0, h * 0.35, 0, h);
    g.addColorStop(0, "rgba(0,0,0,0)");
    g.addColorStop(1, u.pattern_color || "#000000");
    ctx.globalAlpha = A * (0.75);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  }
  ctx.restore();
}

/**
 * Pattern with its placement controls: scale, turn and slide. Turned or slid patterns are drawn
 * once off-screen and tiled, so the edges never show a gap.
 */
function placePattern(ctx, pu, w, h, u) {
  const sc = Number(u.pattern_scale || 1);
  const rot = (Number(u.pattern_rotation || 0) * Math.PI) / 180;
  const ox = Number(u.pattern_offset_x || 0) * w;
  const oy = Number(u.pattern_offset_y || 0) * h;
  ctx.translate(w / 2 + ox, h / 2 + oy);
  ctx.rotate(rot);
  ctx.scale(sc, sc);
  ctx.translate(-w / 2, -h / 2);
  if (!rot && !ox && !oy) {
    drawPattern(ctx, pu, w, h);
    return;
  }
  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  drawPattern(off.getContext("2d"), pu, w, h);
  const pat = ctx.createPattern(off, "repeat");
  if (!pat) return;
  ctx.fillStyle = pat;
  ctx.fillRect(-w * 1.5, -h * 1.5, w * 4, h * 4);
}

/** Palette for the 8x8 pixel patch: 0 = clear, then four uniform colours. */
export function patchPalette(u) {
  return [null, u.number_outline, u.stripe_color, u.stripe_accent, u.number_color];
}

/** Fabric finish laid over the panels: mesh dots, satin sheen or a sublimated weave. */
export function drawTexture(ctx, u, w, h) {
  const t = u.texture || "knit";
  if (t === "knit") return;
  ctx.save();
  if (t === "mesh") {
    ctx.fillStyle = "rgba(0,0,0,0.16)";
    for (let y = 0; y < h; y += 8) for (let x = (y / 8) % 2 ? 4 : 0; x < w; x += 8) ctx.fillRect(x, y, 2.4, 2.4);
  } else if (t === "satin") {
    const g = ctx.createLinearGradient(0, 0, w, 0);
    for (let i = 0; i <= 8; i += 1) g.addColorStop(i / 8, i % 2 ? "rgba(255,255,255,0.16)" : "rgba(0,0,0,0.05)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  } else if (t === "sublimated") {
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 3;
    for (let x = -h; x < w; x += 14) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x + h, h); ctx.stroke(); }
  }
  ctx.restore();
}

/** Numbers in the chosen build: fill, inner and outer strokes, shadow, stitching, metallic, split, hollow, felt. */
function drawNumber(ctx, u, num, x, y, size, lw) {
  const style = u.number_style || "solid";
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineJoin = "round";
  if (style === "drop" || u.number_shadow_color) {
    ctx.fillStyle = u.number_shadow_color || "rgba(0,0,0,0.35)";
    ctx.fillText(num, x + size * 0.04, y + size * 0.04);
  }
  if (style === "double" || u.number_outer_color) {
    ctx.lineWidth = lw * 2.2;
    ctx.strokeStyle = u.number_outer_color || u.stripe_accent || u.number_outline;
    ctx.strokeText(num, x, y);
  }
  ctx.lineWidth = lw;
  ctx.strokeStyle = u.number_outline;
  if (style === "felt") ctx.setLineDash([lw * 0.5, lw * 0.25]);
  ctx.strokeText(num, x, y);
  ctx.setLineDash([]);
  if (style === "split") {
    const g = ctx.createLinearGradient(0, y - size * 0.4, 0, y + size * 0.4);
    g.addColorStop(0, u.number_color);
    g.addColorStop(0.5, u.number_color);
    g.addColorStop(0.5, u.stripe_accent || u.number_outline);
    g.addColorStop(1, u.stripe_accent || u.number_outline);
    ctx.fillStyle = g;
  } else if (u.number_finish === "metallic") {
    const g = ctx.createLinearGradient(x - size * 0.4, y - size * 0.4, x + size * 0.4, y + size * 0.4);
    g.addColorStop(0, u.number_color);
    g.addColorStop(0.45, "#FFFFFF");
    g.addColorStop(0.55, u.number_color);
    g.addColorStop(1, "#3a3a3a");
    ctx.fillStyle = g;
  } else {
    ctx.fillStyle = u.number_color;
  }
  if (style !== "hollow") ctx.fillText(num, x, y);
  if (u.number_stitch) {
    ctx.lineWidth = Math.max(1.5, lw * 0.18);
    ctx.strokeStyle = u.number_stitch;
    ctx.setLineDash([lw * 0.5, lw * 0.3]);
    ctx.strokeText(num, x, y);
    ctx.setLineDash([]);
  }
  ctx.restore();
}

function drawIconPaths(ctx, ic, cx, cy, size, fill, stroke) {
  if (!ic || !Array.isArray(ic.paths)) return;
  const vb = Array.isArray(ic.vb) && ic.vb.length === 4 ? ic.vb : [0, 0, 24, 24];
  const k = size / Math.max(vb[2], vb[3]);
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(k, k);
  ctx.translate(-vb[0] - vb[2] / 2, -vb[1] - vb[3] / 2);
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2 / k;
  ic.paths.forEach((d) => {
    try {
      const p = new Path2D(d);
      ctx.stroke(p);
      ctx.fill(p, "evenodd");
    } catch {
      /* bad path */
    }
  });
  ctx.restore();
}

export function drawPatch(ctx, u, cx, cy, size, crestImg) {
  const kind = u.shoulder_patch || "none";
  if (kind === "none") return;
  ctx.save();
  if (kind === "icon") {
    drawIconPaths(ctx, u.patch_icon, cx, cy, size, u.number_color, u.number_outline);
  } else if (kind === "pixel") {
    const px = String(u.patch_pixels || "");
    const pal = patchPalette(u);
    const cell = size / 8;
    for (let i = 0; i < 64; i += 1) {
      const c = pal[Number(px[i] || 0)];
      if (!c) continue;
      ctx.fillStyle = c;
      ctx.fillRect(cx - size / 2 + (i % 8) * cell, cy - size / 2 + Math.floor(i / 8) * cell, cell + 0.5, cell + 0.5);
    }
  } else if (kind === "crest" && crestImg) {
    ctx.drawImage(crestImg, cx - size / 2, cy - size / 2, size, size);
  } else {
    ctx.fillStyle = u.stripe_color;
    ctx.strokeStyle = u.number_outline;
    ctx.lineWidth = size * 0.08;
    ctx.beginPath();
    if (kind === "star") {
      for (let i = 0; i < 10; i += 1) {
        const r = i % 2 ? size * 0.22 : size * 0.5;
        const a = (Math.PI * i) / 5 - Math.PI / 2;
        ctx.lineTo(cx + Math.cos(a) * r, cy + Math.sin(a) * r);
      }
    } else {
      ctx.arc(cx, cy, size * 0.46, 0, Math.PI * 2);
    }
    ctx.closePath();
    ctx.stroke();
    ctx.fill();
    ctx.fillStyle = u.number_color;
    ctx.font = `900 ${size * (kind === "cup" ? 0.42 : 0.36)}px ${FONT_FAMILY.block}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    if (kind === "anniversary") ctx.fillText(String(u.patch_text || "25"), cx, cy);
    if (kind === "cup") ctx.fillText("🏆", cx, cy);
  }
  ctx.restore();
}

function drawHighlight(ctx, rect) {
  if (!rect) return;
  ctx.save();
  ctx.strokeStyle = "#ffe23a";
  ctx.lineWidth = 6;
  ctx.setLineDash([18, 12]);
  ctx.strokeRect(rect[0] + 3, rect[1] + 3, rect[2] - 6, rect[3] - 6);
  ctx.restore();
}

/** Which uniform field a point on the torso texture belongs to (uv from the raycast). */
function torsoRegion(uv) {
  if (!uv) return "body";
  const y = 1 - uv.y; // canvas space: 0 = neck, 1 = hem
  const x = uv.x;
  if (y < 0.17) return "shoulder";
  if (y > 0.73 && y < 0.88) return "stripe_color";
  if (Math.abs(x - 0.75) < 0.12 && y > 0.12 && y < 0.24) return "name_color";
  if (Math.abs(x - 0.75) < 0.12 && y > 0.3 && y < 0.65) return "number_color";
  return "body";
}

function torsoRect(region) {
  switch (region) {
    case "shoulder": return [0, 0, TEX_W, TEX_H * 0.17];
    case "stripe_color": return [0, TEX_H * 0.73, TEX_W, TEX_H * 0.15];
    case "name_color": return [BACK_X - 130, TEX_H * 0.1, 260, TEX_H * 0.14];
    case "number_color": return [BACK_X - 150, TEX_H * 0.3, 300, TEX_H * 0.35];
    case "body": return [0, TEX_H * 0.17, TEX_W, TEX_H * 0.56];
    case "hem_color": return [0, TEX_H * 0.95, TEX_W, TEX_H * 0.05];
    case "side_panel_color": return [TEX_W / 2 - 60, TEX_H * 0.32, 120, TEX_H * 0.68];
    default: return null;
  }
}

function drawArchedText(ctx, text, cx, cy, radius, size, color, font) {
  ctx.save();
  ctx.font = `900 ${size}px ${font}`;
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const chars = String(text || "").toUpperCase().split("");
  const widths = chars.map((c) => ctx.measureText(c).width + size * 0.08);
  const total = widths.reduce((a, b) => a + b, 0);
  let angle = -total / radius / 2;
  chars.forEach((c, i) => {
    const a = angle + widths[i] / radius / 2;
    ctx.save();
    ctx.translate(cx + Math.sin(a) * radius, cy + radius - Math.cos(a) * radius);
    ctx.rotate(a);
    ctx.fillText(c, 0, 0);
    ctx.restore();
    angle += widths[i] / radius;
  });
  ctx.restore();
}

// ---- jersey construction in 3D: the flat template's coordinates mapped onto the textures.
// Torso: flat x 84..316 around a centre of 200, y 28 (neck) .. 410 (hem). Sleeves: the flat
// sleeve frame (x across the arm, y -150 shoulder .. +10 cuff) onto the 512x256 sleeve canvas.
const STAR_SPOTS = [[120, 170], [180, 220], [250, 160], [290, 240], [140, 270], [220, 300], [270, 300], [110, 230]];
const FLAT_K = 2;
const flatY = (y) => ((Number(y) - 28) * TEX_H) / 382;
const torsoX = (view, x) => (view === "back" ? BACK_X : FRONT_X) + (Number(x) - 200) * FLAT_K;
const SLEEVE_K = 1.65;

function starPath(r) {
  const p = new Path2D();
  for (let k = 0; k < 10; k += 1) {
    const rr = k % 2 ? r * 0.42 : r;
    const a = (Math.PI * k) / 5 - Math.PI / 2;
    if (k) p.lineTo(Math.cos(a) * rr, Math.sin(a) * rr); else p.moveTo(Math.cos(a) * rr, Math.sin(a) * rr);
  }
  p.closePath();
  return p;
}

function drawCurvedText(ctx, text, size, spacing, curve) {
  const chars = String(text || "").toUpperCase().split("");
  const widths = chars.map((c) => ctx.measureText(c).width + spacing);
  const total = widths.reduce((a, b) => a + b, 0);
  const R = 40 + (1 - Math.min(1, Math.abs(curve))) * 360;
  let a = -total / R / 2;
  chars.forEach((c, i) => {
    const mid = a + widths[i] / R / 2;
    ctx.save();
    if (curve > 0) {
      ctx.translate(Math.sin(mid) * R, R - Math.cos(mid) * R);
      ctx.rotate(mid);
    } else {
      ctx.translate(Math.sin(mid) * R, -R + Math.cos(mid) * R);
      ctx.rotate(-mid);
    }
    ctx.strokeText(c, 0, 0);
    ctx.fillText(c, 0, 0);
    ctx.restore();
    a += widths[i] / R;
  });
}

/** One artwork item on a canvas, at (cx, cy) with the surface's flat->pixel factor k. */
function drawArt(ctx, a0, cx, cy, k, crestImg, lib = []) {
  if (!a0 || a0.hidden) return;
  let a = a0;
  if (a0.kind === "mark") {
    const it = lib[Number(a0.mark || 0)];
    if (!it || !["pixel", "icon", "text"].includes(it.kind)) return;
    a = { ...a0, ...it, kind: it.kind };
  }
  const s = Number(a.scale || 1) * k;
  const fill = !a.fill || a.fill === "none" ? null : a.fill;
  const stroke = !a.stroke || a.stroke === "none" ? null : a.stroke;
  ctx.save();
  ctx.globalAlpha *= Math.max(0.1, Math.min(1, Number(a0.opacity ?? 1)));
  ctx.translate(cx, cy);
  ctx.rotate((Number(a.rotation || 0) * Math.PI) / 180);
  ctx.scale(a.flip ? -s : s, s);
  ctx.lineJoin = "round";
  ctx.fillStyle = fill || "rgba(0,0,0,0)";
  ctx.strokeStyle = stroke || "rgba(0,0,0,0)";
  ctx.lineWidth = Number(a.stroke_width ?? 2) * 2;
  if (a.mode === "backing" && a.kind !== "panel") {
    const pad = Number(a.backing_pad ?? 6);
    ctx.save();
    ctx.fillStyle = a.backing_color || "#F3E9D2";
    ctx.beginPath();
    if (a.backing_shape === "rect") ctx.rect(-20 - pad, -20 - pad, 40 + pad * 2, 40 + pad * 2);
    else ctx.arc(0, 0, 22 + pad, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  if (a.finish === "metallic" && fill) {
    const g = ctx.createLinearGradient(-20, -20, 20, 20);
    g.addColorStop(0, fill);
    g.addColorStop(0.45, "#FFFFFF");
    g.addColorStop(0.55, fill);
    g.addColorStop(1, "#3a3a3a");
    ctx.fillStyle = g;
  }
  if (a.mode === "cutout" && a.kind !== "pixel") {
    // cut-out reads as an open outline of the shape on the base colour
    ctx.fillStyle = "rgba(0,0,0,0)";
    if (!stroke) { ctx.strokeStyle = fill || "#FFFFFF"; ctx.lineWidth = 3; }
  }
  if (a.kind === "panel") {
    const pts = Array.isArray(a.points) ? a.points : [];
    ctx.restore();
    ctx.save();
    ctx.globalAlpha *= Math.max(0.1, Math.min(1, Number(a0.opacity ?? 1)));
    ctx.translate(cx, cy);
    ctx.rotate((Number(a.rotation || 0) * Math.PI) / 180);
    if (a.flip) ctx.scale(-1, 1);
    ctx.beginPath();
    pts.forEach(([px, py], i) => (i ? ctx.lineTo(px * s, py * s) : ctx.moveTo(px * s, py * s)));
    ctx.closePath();
    ctx.fillStyle = fill || "rgba(0,0,0,0)";
    ctx.strokeStyle = stroke || "rgba(0,0,0,0)";
    ctx.lineWidth = Number(a.stroke_width ?? 0) * k;
    if (fill) ctx.fill();
    if (stroke) ctx.stroke();
  } else if (a.kind === "text") {
    const size = Number(a.size || 34);
    ctx.font = `900 ${size}px ${FONT_FAMILY[a.font] || FONT_FAMILY.block}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const c = Number(a.curve || 0);
    if (Math.abs(c) < 0.02) {
      try { ctx.letterSpacing = `${Number(a.spacing || 0)}px`; } catch { /* older canvas */ }
      if (stroke) ctx.strokeText(String(a.text || "").toUpperCase(), 0, 0);
      if (fill) ctx.fillText(String(a.text || "").toUpperCase(), 0, 0);
    } else {
      drawCurvedText(ctx, a.text, size, Number(a.spacing || 0), c);
    }
  } else if (a.kind === "star") {
    const p = starPath(20);
    if (stroke) ctx.stroke(p);
    if (fill) ctx.fill(p);
  } else if (a.kind === "icon") {
    ctx.restore();
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate((Number(a.rotation || 0) * Math.PI) / 180);
    ctx.scale(a.flip ? -1 : 1, 1);
    drawIconPaths(ctx, a.icon, 0, 0, 40 * s, fill || "rgba(0,0,0,0)", stroke || "rgba(0,0,0,0)");
  } else if (a.kind === "pixel") {
    const pal = [null, stroke || "#071233", fill || "#FFFFFF", a.color3 || "#FFE23A", a.color4 || "#D3242C"];
    String(a.pixels || "").split("").forEach((ch, i) => {
      const col = pal[Number(ch)];
      if (!col) return;
      ctx.fillStyle = col;
      ctx.fillRect(-20 + (i % 8) * 5, -20 + Math.floor(i / 8) * 5, 5.3, 5.3);
    });
  } else if (a.kind === "crest" && crestImg) {
    ctx.drawImage(crestImg, -20, -20, 40, 40);
  }
  ctx.restore();
}

function drawGroupBands(ctx, g, cx, y0, k, width) {
  const bands = Array.isArray(g.bands) ? g.bands : [];
  const total = bands.reduce((t, b, i) => t + Number(b.width || 0) + (i < bands.length - 1 ? Number(b.gap || 0) : 0), 0);
  ctx.save();
  ctx.translate(cx, y0);
  ctx.rotate((Number(g.angle || 0) * Math.PI) / 180);
  let y = (-total / 2) * k;
  bands.forEach((b) => {
    ctx.fillStyle = b.color;
    ctx.fillRect(-width, y, width * 2, Number(b.width || 0) * k);
    y += (Number(b.width || 0) + Number(b.gap || 0)) * k;
  });
  ctx.restore();
}

/** Sleeve bands. An angled band follows the arm round so it never breaks at the seam. */
function drawArmBands(ctx, g, y0, k, w) {
  const slope = Math.tan((Number(g.angle || 0) * Math.PI) / 180);
  if (!slope) { drawGroupBands(ctx, g, w / 2, y0, k, w); return; }
  const flat = { ...g, angle: 0 };
  for (let x = 0; x < w; x += 2) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, -SLEEVE_H, 2.5, SLEEVE_H * 3);
    ctx.clip();
    drawGroupBands(ctx, flat, w / 2, y0 + slope * 27 * k * Math.sin((x / w) * Math.PI * 2), k, w);
    ctx.restore();
  }
}

function patternClipTorso(ctx, u) {
  const z = u.pattern_zone || "body";
  if (z === "upper") ctx.rect(0, 0, TEX_W, flatY(205));
  else if (z === "lower") ctx.rect(0, flatY(240), TEX_W, TEX_H);
  else if (z === "hem") ctx.rect(0, flatY(330), TEX_W, TEX_H);
  else ctx.rect(0, 0, TEX_W, TEX_H);
}

/** Paint inside one half of the torso texture (the front or the back) so nothing wraps round the side seam. */
function onHalf(ctx, side, paint) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(side === "back" ? TEX_W / 2 : 0, 0, TEX_W / 2, TEX_H);
  ctx.clip();
  paint();
  ctx.restore();
}

export function drawTorso(canvas, u, preview, crestImg, hl) {
  const ctx = canvas.getContext("2d");
  ctx.setTransform(canvas.width / TEX_W, 0, 0, canvas.height / TEX_H, 0, 0);
  const lib = Array.isArray(u.__lib) ? u.__lib : [];
  ctx.fillStyle = u.body;
  ctx.fillRect(0, 0, TEX_W, TEX_H);
  if (u.back_body) {
    ctx.fillStyle = u.back_body;
    ctx.fillRect(TEX_W / 2, 0, TEX_W / 2, TEX_H);
  }
  if ((u.pattern_zone || "body") !== "sleeves") {
    ctx.save();
    ctx.beginPath();
    patternClipTorso(ctx, u);
    ctx.clip();
    placePattern(ctx, u, TEX_W, TEX_H, u);
    ctx.restore();
  }
  // side panels down both flanks, and a contrast hem
  if (u.side_panels) {
    ctx.fillStyle = u.side_panel_color || u.stripe_color;
    const y0 = flatY(150);
    [[0, 48], [TEX_W - 48, 48], [TEX_W / 2 - 48, 96]].forEach(([x, w]) => ctx.fillRect(x, y0, w, TEX_H - y0));
  }
  if (u.hem_color) {
    ctx.fillStyle = u.hem_color;
    ctx.fillRect(0, flatY(394), TEX_W, TEX_H);
  }
  // chest band (Blackhawks / Oilers style) under the crest
  if (u.chest_band) {
    ctx.fillStyle = u.chest_band_color || u.stripe_color;
    ctx.fillRect(0, flatY(146), TEX_W, flatY(172) - flatY(146));
    ctx.fillStyle = u.stripe_accent || u.number_outline;
    ctx.fillRect(0, flatY(142), TEX_W, flatY(146) - flatY(142));
    ctx.fillRect(0, flatY(172), TEX_W, flatY(176) - flatY(172));
  }
  // shoulder yoke in its cut, plus optional piping along its edge
  const yd = flatY(Number(u.yoke_depth || 92) + (u.yoke_shape === "full" ? 30 : 0));
  const shape = u.yoke_shape || "square";
  const yokePath = () => {
    ctx.beginPath();
    for (const cx of [FRONT_X, BACK_X]) {
      const L = cx - TEX_W / 4;
      const R = cx + TEX_W / 4;
      ctx.moveTo(L, 0);
      if (shape === "raglan") {
        // raglan: the sleeve colour runs in a diagonal from the collar down to each underarm
        ctx.lineTo(L, yd * 1.25); ctx.lineTo(cx - 64, 0); ctx.closePath();
        ctx.moveTo(R, 0); ctx.lineTo(R, yd * 1.25); ctx.lineTo(cx + 64, 0); ctx.closePath();
        continue;
      }
      if (shape === "rounded") { ctx.lineTo(L, yd * 0.72); ctx.quadraticCurveTo(cx, yd * 1.32, R, yd * 0.72); }
      else if (shape === "pointed") { ctx.lineTo(L, yd * 0.72); ctx.lineTo(cx, yd * 1.22); ctx.lineTo(R, yd * 0.72); }
      else { ctx.lineTo(L, yd); ctx.lineTo(R, yd); }
      ctx.lineTo(R, 0);
      ctx.closePath();
    }
  };
  ctx.fillStyle = u.shoulder;
  yokePath();
  ctx.fill();
  if (u.piping) {
    ctx.save();
    ctx.strokeStyle = u.piping_color || u.stripe_accent;
    ctx.lineWidth = Number(u.piping_width || 2) * FLAT_K;
    yokePath();
    ctx.stroke();
    [0, TEX_W / 2, TEX_W].forEach((x) => { ctx.beginPath(); ctx.moveTo(x, yd); ctx.lineTo(x, TEX_H); ctx.stroke(); });
    ctx.restore();
  }
  // stripes: custom groups replace the presets
  const groups = Array.isArray(u.stripe_groups) ? u.stripe_groups : [];
  if (groups.length) {
    groups.forEach((g) => {
      if (g.hidden) return;
      const y0 = Number(g.pos ?? 0.8) * TEX_H;
      const k = TEX_H / 382;
      const wraps = g.zone === "body" || g.zone === "body_sleeves";
      if (wraps || g.zone === "front") onHalf(ctx, "front", () => drawGroupBands(ctx, g, FRONT_X, y0, k, TEX_W));
      if (wraps || g.zone === "back") onHalf(ctx, "back", () => drawGroupBands(ctx, g, BACK_X, y0, k, TEX_W));
    });
  } else if (u.waist_stripe) {
    drawStripes(ctx, u, flatY(322), (420 * TEX_H) / 382, TEX_W);
  }
  // collar: V notch on the chest
  ctx.fillStyle = u.collar_color;
  if (u.collar === "crew" || u.collar === "mock") {
    ctx.fillRect(FRONT_X - 70, 0, 140, TEX_H * (u.collar === "mock" ? 0.055 : 0.03));
    if (u.collar === "mock") ctx.fillRect(BACK_X - 70, 0, 140, TEX_H * 0.04);
  } else if (u.collar === "bib") {
    // old-time bib: a wide rounded V that sits low on the chest
    ctx.beginPath();
    ctx.moveTo(FRONT_X - 92, 0);
    ctx.lineTo(FRONT_X + 92, 0);
    ctx.quadraticCurveTo(FRONT_X + 70, TEX_H * 0.16, FRONT_X, TEX_H * 0.17);
    ctx.quadraticCurveTo(FRONT_X - 70, TEX_H * 0.16, FRONT_X - 92, 0);
    ctx.fill();
    ctx.fillStyle = u.body;
    ctx.beginPath();
    ctx.moveTo(FRONT_X - 70, 0);
    ctx.lineTo(FRONT_X + 70, 0);
    ctx.quadraticCurveTo(FRONT_X + 50, TEX_H * 0.11, FRONT_X, TEX_H * 0.12);
    ctx.quadraticCurveTo(FRONT_X - 50, TEX_H * 0.11, FRONT_X - 70, 0);
    ctx.fill();
  } else if (u.collar === "wishbone") {
    // V with a contrast insert down the middle
    ctx.beginPath();
    ctx.moveTo(FRONT_X - 76, 0); ctx.lineTo(FRONT_X + 76, 0); ctx.lineTo(FRONT_X, TEX_H * 0.11); ctx.closePath();
    ctx.fill();
    ctx.fillStyle = u.collar_insert || u.stripe_accent || u.body;
    ctx.beginPath();
    ctx.moveTo(FRONT_X - 46, 0); ctx.lineTo(FRONT_X + 46, 0); ctx.lineTo(FRONT_X, TEX_H * 0.072); ctx.closePath();
    ctx.fill();
  } else {
    const depth = u.collar === "lace" || u.collar === "laced-v" ? 0.12 : 0.09;
    ctx.beginPath();
    ctx.moveTo(FRONT_X - 70, 0);
    ctx.lineTo(FRONT_X + 70, 0);
    ctx.lineTo(FRONT_X, TEX_H * depth);
    ctx.closePath();
    ctx.fill();
    if (u.collar !== "v-neck") {
      ctx.strokeStyle = u.body;
      ctx.lineWidth = 3;
      for (let i = 1; i <= 3; i += 1) {
        const y = (TEX_H * depth * i) / 4;
        ctx.beginPath();
        ctx.moveTo(FRONT_X - 14, y);
        ctx.lineTo(FRONT_X + 14, y);
        ctx.stroke();
      }
    }
  }
  if (u.laces) {
    ctx.save();
    ctx.strokeStyle = u.stripe_accent || "#ffffff";
    ctx.lineWidth = 5;
    ctx.lineCap = "round";
    for (let i = 0; i < 3; i += 1) {
      const y = 18 + i * 22;
      ctx.beginPath();
      ctx.moveTo(FRONT_X - 16, y);
      ctx.lineTo(FRONT_X + 16, y + 16);
      ctx.moveTo(FRONT_X + 16, y);
      ctx.lineTo(FRONT_X - 16, y + 16);
      ctx.stroke();
    }
    ctx.restore();
  }
  if (u.front_text) {
    drawArchedText(ctx, String(u.front_text), FRONT_X, TEX_H * 0.3, 360, 74, u.number_color, FONT_FAMILY[u.number_font] || FONT_FAMILY.block);
  }
  // crest, wherever it was dragged on the flat template
  const mark = Number(u.chest_mark ?? -1) >= 0 ? lib[Number(u.chest_mark)] : null;
  if ((crestImg || mark) && !u.front_text && !u.crest_hidden) {
    const size = 130 * FLAT_K * Number(u.crest_scale || 1);
    const cx = FRONT_X + Number(u.crest_x || 0) * 120 * FLAT_K;
    const cy = flatY(196 + Number(u.crest_y || 0) * 120);
    ctx.save();
    const ow = Number(u.crest_outline_width ?? 2) * FLAT_K;
    if (u.crest_outline_color && ow > 0) {
      const o = u.crest_outline_color;
      try { ctx.filter = `drop-shadow(${ow}px 0 0 ${o}) drop-shadow(-${ow}px 0 0 ${o}) drop-shadow(0 ${ow}px 0 ${o}) drop-shadow(0 -${ow}px 0 ${o})`; } catch { /* no filter support */ }
    }
    if (u.crest_finish === "twill" || u.crest_finish === "felt") { ctx.shadowColor = "rgba(0,0,0,0.35)"; ctx.shadowOffsetY = 4; ctx.shadowBlur = 3; }
    if (mark) drawArt(ctx, { ...mark, kind: mark.kind, x: 0, y: 0, scale: size / 40 / FLAT_K, fill: u.number_color, stroke: u.number_outline, stroke_width: 2 }, cx, cy, FLAT_K, crestImg, lib);
    else ctx.drawImage(crestImg, cx - size / 2, cy - size / 2, size, size);
    ctx.restore();
    if (u.crest_finish === "embroidered") {
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, size * 0.47, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }
  if (u.front_number && String(preview.number ?? "")) {
    const fs = Number(u.front_number_size || 38) * FLAT_K;
    ctx.save();
    ctx.font = `900 ${fs}px ${FONT_FAMILY[u.number_font] || FONT_FAMILY.block}`;
    drawNumber(ctx, u, String(preview.number), torsoX("front", u.front_number_x ?? 200), flatY(u.front_number_y ?? 290), fs, fs * 0.08);
    ctx.restore();
  }
  const font = FONT_FAMILY[u.number_font] || FONT_FAMILY.block;
  if (u.captain_letter && preview.letter) {
    ctx.save();
    ctx.font = `900 64px ${font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 8;
    const lx = torsoX("front", u.letter_x ?? 262);
    const ly = flatY(u.letter_y ?? 124);
    ctx.strokeStyle = u.letter_outline || u.number_outline;
    ctx.strokeText(preview.letter, lx, ly);
    ctx.fillStyle = u.number_color;
    ctx.fillText(preview.letter, lx, ly);
    ctx.restore();
  }
  const name = String(preview.name || "").toUpperCase();
  if (name) {
    const nsz = 44 * (Number(u.name_size || 22) / 22);
    const ny = Number(u.name_y || 0) * FLAT_K;
    const arc = Number(u.name_arc ?? 1);
    if (u.nameplate === "straight" || arc < 0.05) {
      ctx.save();
      ctx.font = `900 ${nsz}px ${font}`;
      try { ctx.letterSpacing = `${Number(u.name_spacing ?? 2) * FLAT_K}px`; } catch { /* older canvas */ }
      ctx.fillStyle = u.name_color;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(name, BACK_X, TEX_H * 0.2 + ny);
      ctx.restore();
    } else {
      drawArchedText(ctx, name, BACK_X, TEX_H * (u.nameplate === "vertical-arch" ? 0.15 : 0.18) + ny, 420 / arc, nsz, u.name_color, font);
    }
  }
  const num = String(preview.number ?? "");
  if (num) {
    const ns = Number(u.number_scale || 1);
    ctx.save();
    ctx.font = `900 ${250 * ns}px ${font}`;
    drawNumber(ctx, u, num, BACK_X, TEX_H * 0.47 + Number(u.number_y || 0) * FLAT_K, 250 * ns, 18 * ns);
    ctx.restore();
  }
  // artwork on the front and back, in list order
  (Array.isArray(u.art) ? u.art : []).forEach((a) => {
    if (a.side === "front" || a.side === "back") onHalf(ctx, a.side, () => drawArt(ctx, a, torsoX(a.side, a.x), flatY(a.y), FLAT_K, crestImg, lib));
  });
  drawTexture(ctx, u, TEX_W, TEX_H);
  if (hl) drawHighlight(ctx, torsoRect(hl));
}

function vintageWash(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 0.07;
  for (let i = 0; i < 6000; i += 1) {
    ctx.fillStyle = i % 2 ? "#5a4320" : "#fff3d6";
    ctx.fillRect(Math.random() * canvas.width, Math.random() * canvas.height, 2, 2);
  }
  ctx.restore();
}

/** One arm. `arm` is the player's own arm: "r" (screen-left from the front) or "l". */
export function drawSleeve(canvas, u, preview, crestImg, hl, arm = "r") {
  const ctx = canvas.getContext("2d");
  const w = SLEEVE_W;
  const h = SLEEVE_H;
  ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
  // Every height below is the flat template's: y -150 (shoulder) to +10 (cuff) in the sleeve frame.
  const at = (y) => ((y + 150) / 160) * h;
  ctx.fillStyle = u.sleeve_link === false && arm === "l" ? (u.sleeve2 || u.sleeve) : u.sleeve;
  ctx.fillRect(0, 0, w, h);
  const pz = u.pattern_zone || "body";
  if (pz === "sleeves" || pz === "all") {
    ctx.save();
    placePattern(ctx, { ...u, pattern: ["sash", "split"].includes(u.pattern) ? "none" : u.pattern }, w, h, u);
    ctx.restore();
  }
  ctx.fillStyle = u.shoulder;
  ctx.fillRect(0, 0, w, h * sleeveYokeReach(u));
  if (u.elbow_stripes) {
    ctx.fillStyle = u.stripe_color;
    ctx.fillRect(0, at(-122), w, at(-112) - at(-122));
    ctx.fillStyle = u.stripe_accent;
    ctx.fillRect(0, at(-106), w, at(-101) - at(-106));
  }
  const ep = u.elbow_patch || "none";
  if (ep !== "none") {
    ctx.fillStyle = u.elbow_patch_color || u.shoulder;
    const ex = w * 0.75;
    const ey = at(-78);
    ctx.beginPath();
    if (ep === "wrap") ctx.rect(0, at(-90), w, at(-66) - at(-90));
    else if (ep === "diamond") { ctx.moveTo(ex, ey - h * 0.12); ctx.lineTo(ex + w * 0.08, ey); ctx.lineTo(ex, ey + h * 0.12); ctx.lineTo(ex - w * 0.08, ey); ctx.closePath(); }
    else ctx.ellipse(ex, ey, w * 0.08, h * 0.12, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  const groups = (Array.isArray(u.stripe_groups) ? u.stripe_groups : []).filter((g) => !g.hidden && (g.zone === "sleeves" || g.zone === "body_sleeves" || g.zone === `sleeve_${arm}`));
  if ((u.stripe_groups || []).length) {
    groups.forEach((g) => drawArmBands(ctx, g, Number(g.pos ?? 0.8) * h, h / 160, w));
  } else {
    drawStripes(ctx, u, at(-64), (260 / 160) * h, w);
  }
  if (u.cuff_color) {
    ctx.fillStyle = u.cuff_color;
    const cs = u.cuff_style || "wide";
    if (cs === "narrow") ctx.fillRect(0, at(2), w, h - at(2));
    else if (cs === "split") {
      ctx.fillRect(0, at(-16), w, at(-1) - at(-16));
      ctx.fillStyle = u.stripe_accent;
      ctx.fillRect(0, at(-1), w, h - at(-1));
    } else ctx.fillRect(0, at(-16), w, h - at(-16));
  }
  const hasPatch = (u.shoulder_patch || "none") !== "none";
  if (hasPatch) drawPatch(ctx, u, w * 0.25, h * 0.16, h * 0.24, crestImg);
  const num = u.sleeve_numbers === false ? "" : String(preview.number ?? "");
  if (num) {
    ctx.save();
    ctx.font = `900 ${h * 0.22 * Number(u.sleeve_number_scale || 1)}px ${FONT_FAMILY[u.number_font] || FONT_FAMILY.block}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = 8;
    ctx.strokeStyle = u.number_outline;
    const sy = (hasPatch ? h * 0.44 : h * 0.32) + (Number(u.sleeve_number_y || 0) / 160) * h;
    ctx.strokeText(num, w * 0.25, sy);
    ctx.fillStyle = u.number_color;
    if ((u.number_style || "solid") !== "hollow") ctx.fillText(num, w * 0.25, sy);
    ctx.restore();
  }
  (Array.isArray(u.art) ? u.art : []).forEach((a) => {
    if (a.side === `sleeve_${arm}`) drawArt(ctx, a, w * 0.25 + Number(a.x || 0) * SLEEVE_K, ((Number(a.y || 0) + 150) / 160) * h, SLEEVE_K, crestImg, u.__lib || []);
  });
  drawTexture(ctx, { ...u, texture: u.sleeve_texture || u.texture }, w, h);
  if (hl === "sleeve" || (hl === "sleeve2" && arm === "l")) drawHighlight(ctx, [0, 0, w, h * 0.66]);
  if (hl === "stripe_color") drawHighlight(ctx, [0, h * 0.66, w, h * 0.34]);
  if (hl === "cuff_color") drawHighlight(ctx, [0, h * 0.86, w, h * 0.14]);
}

export function useCrestImage(crest, fallbackSrc, onReady) {
  const [img, setImg] = React.useState(null);
  const svg = useMemo(() => (crest ? crestToSvgString(crest, 512) : null), [crest]);
  useEffect(() => {
    let url = null;
    let alive = true;
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => {
      if (alive) {
        setImg(im);
        onReady?.();
      }
    };
    im.onerror = () => alive && setImg(null);
    if (svg) {
      url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
      im.src = url;
    } else if (fallbackSrc) {
      im.src = fallbackSrc;
    } else {
      setImg(null);
    }
    return () => {
      alive = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [svg, fallbackSrc, onReady]);
  return img;
}

/** Raycast uv on the torso → the flat template's side and x/y (inverse of torsoX / flatY). */
export function uvToTorso(uv) {
  const X = uv.x * TEX_W;
  const Y = (1 - uv.y) * TEX_H;
  const back = X >= TEX_W / 2;
  const x = 200 + (X - (back ? BACK_X : FRONT_X)) / FLAT_K;
  const y = (Y * 382) / TEX_H + 28;
  return { side: back ? "back" : "front", x: Math.round(Math.max(40, Math.min(360, x))), y: Math.round(Math.max(10, Math.min(430, y))) };
}

/** Raycast uv on a sleeve → that sleeve's frame (x across the arm, y from shoulder -150 to cuff +10). */
export function uvToSleeve(uv, arm) {
  const x = (uv.x * 512 - 128) / SLEEVE_K;
  const y = ((1 - uv.y) * 256 * 160) / 256 - 150;
  return { side: `sleeve_${arm}`, x: Math.round(Math.max(-90, Math.min(90, x))), y: Math.round(Math.max(-180, Math.min(40, y))) };
}

/** The Shine setting wins; at its default each fabric keeps its own finish. */
function fabricRoughness(u) {
  const set = Number(u.fabric_roughness ?? 0.78);
  if (Math.abs(set - 0.78) > 0.004) return set;
  return u.texture === "satin" ? 0.42 : u.texture === "mesh" ? 0.92 : set;
}

function Jersey({ uniform, crest, crestFallbackSrc, preview, onPickRegion, activeRegion, placeArt, onPlaceArt }) {
  const invalidate = useThree((s) => s.invalidate);
  const [hover, setHover] = useState(null);
  const placing = !!placeArt && typeof onPlaceArt === "function";
  const pickable = typeof onPickRegion === "function" && !placing;
  const dragRef = useRef({ on: false, raf: 0 });
  useEffect(() => {
    const up = () => { dragRef.current.on = false; };
    window.addEventListener("pointerup", up);
    return () => window.removeEventListener("pointerup", up);
  }, []);
  // Place mode: press on the jersey to drop the picked artwork there, drag to slide it across the cloth.
  const placeBind = (toSpot) => (placing ? {
    onPointerDown: (e) => {
      e.stopPropagation();
      if (!e.uv) return;
      dragRef.current.on = true;
      const p = toSpot(e.uv);
      onPlaceArt(p.side, p.x, p.y);
    },
    onPointerMove: (e) => {
      e.stopPropagation();
      document.body.style.cursor = "crosshair";
      if (!dragRef.current.on || !e.uv) return;
      const p = toSpot(e.uv);
      cancelAnimationFrame(dragRef.current.raf);
      dragRef.current.raf = requestAnimationFrame(() => onPlaceArt(p.side, p.x, p.y));
    },
    onPointerOut: () => { document.body.style.cursor = ""; },
  } : {});
  const crestImg = useCrestImage(crest, crestFallbackSrc, invalidate);
  const torsoCanvas = useMemo(() => Object.assign(document.createElement("canvas"), { width: TEX_W * TEX_SCALE, height: TEX_H * TEX_SCALE }), []);
  // One canvas per arm so an asymmetric alternate (different sleeve colour, stripes or art) works.
  const sleeveCanvas = useMemo(() => Object.assign(document.createElement("canvas"), { width: SLEEVE_W * TEX_SCALE, height: SLEEVE_H * TEX_SCALE }), []);
  const sleeveCanvasL = useMemo(() => Object.assign(document.createElement("canvas"), { width: SLEEVE_W * TEX_SCALE, height: SLEEVE_H * TEX_SCALE }), []);
  const torsoTex = useMemo(() => {
    const t = new THREE.CanvasTexture(torsoCanvas);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 8;
    return t;
  }, [torsoCanvas]);
  const sleeveTex = useMemo(() => {
    const t = new THREE.CanvasTexture(sleeveCanvas);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 8;
    return t;
  }, [sleeveCanvas]);
  const sleeveTexL = useMemo(() => {
    const t = new THREE.CanvasTexture(sleeveCanvasL);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 8;
    return t;
  }, [sleeveCanvasL]);
  const geo = useMemo(() => {
    // Lathe profile bottom -> neck: flared hem, straight body, chest, sloped shoulders.
    // Same UV layout as a cylinder (u around, v up), seam on the left side.
    const profile = [
      [0.7, -0.78], [0.67, -0.55], [0.63, -0.2], [0.62, 0.2], [0.63, 0.42], [0.6, 0.56],
      [0.5, 0.67], [0.36, 0.74], [0.24, 0.78], [0.2, 0.8],
    ].map(([r, y]) => new THREE.Vector2(r, y));
    const torso = new THREE.LatheGeometry(profile, 64, -Math.PI / 2);
    // Lathe V follows profile index; remap to height so the texture isn't squeezed into the shoulders.
    const pos = torso.attributes.position;
    const uv = torso.attributes.uv;
    for (let i = 0; i < uv.count; i += 1) uv.setY(i, (pos.getY(i) + 0.78) / 1.58);
    uv.needsUpdate = true;
    // Sleeve: full at the shoulder, tapering to the cuff, with a rounded cap that sits inside the torso.
    const arm = [
      [0.19, -0.94], [0.205, -0.8], [0.235, -0.5], [0.262, -0.2], [0.275, 0], [0.262, 0.08], [0.215, 0.16], [0.12, 0.215], [0.01, 0.23],
    ].map(([rad, y]) => new THREE.Vector2(rad, y));
    const sleeve = new THREE.LatheGeometry(arm, 40);
    const sp = sleeve.attributes.position;
    const suv = sleeve.attributes.uv;
    for (let i = 0; i < suv.count; i += 1) suv.setY(i, Math.min(1, (sp.getY(i) + 0.94) / 0.98));
    suv.needsUpdate = true;
    return {
      torso,
      sleeve,
      cuff: new THREE.TorusGeometry(0.19, 0.024, 10, 32),
      hem: new THREE.TorusGeometry(0.7, 0.025, 8, 64),
      collar: new THREE.TorusGeometry(0.21, 0.035, 8, 32),
    };
  }, []);
  const mats = useMemo(() => ({
    torso: new THREE.MeshStandardMaterial({ map: torsoTex, side: THREE.DoubleSide }),
    sleeve: new THREE.MeshStandardMaterial({ map: sleeveTex, side: THREE.DoubleSide }),
    sleeveL: new THREE.MeshStandardMaterial({ map: sleeveTexL, side: THREE.DoubleSide }),
    trim: new THREE.MeshStandardMaterial({}),
    cuff: new THREE.MeshStandardMaterial({}),
  }), [torsoTex, sleeveTex, sleeveTexL]);

  // Redraw textures + recolour materials only when the config changes; then ask for one frame.
  // Only the hovered panel is outlined: a permanent outline hid the design being judged.
  const hl = pickable ? hover?.region || null : null;
  useEffect(() => {
    drawTorso(torsoCanvas, uniform, preview, crestImg, hl);
    drawSleeve(sleeveCanvas, uniform, preview, crestImg, hl, "r");
    drawSleeve(sleeveCanvasL, uniform, preview, crestImg, hl, "l");
    if (uniform.vintage) {
      vintageWash(torsoCanvas);
      vintageWash(sleeveCanvas);
      vintageWash(sleeveCanvasL);
    }
    torsoTex.needsUpdate = true;
    sleeveTex.needsUpdate = true;
    sleeveTexL.needsUpdate = true;
    const rough = fabricRoughness(uniform);
    Object.values(mats).forEach((m) => {
      m.roughness = Math.max(0.2, rough);
      m.metalness = 0.02;
    });
    mats.trim.color.set(uniform.collar_color);
    mats.trim.emissive.set(hl === "collar_color" ? "#6b5600" : "#000000");
    mats.cuff.color.set(uniform.cuff_color || uniform.collar_color);
    mats.cuff.emissive.set(hl === "cuff_color" ? "#6b5600" : "#000000");
    invalidate();
  }, [uniform, preview, crestImg, hl, torsoCanvas, sleeveCanvas, sleeveCanvasL, torsoTex, sleeveTex, sleeveTexL, mats, invalidate]);

  // Hover lights a panel and labels it; click picks it (only when the parent can paint).
  const bind = (resolve) => (pickable ? {
    onPointerMove: (e) => {
      e.stopPropagation();
      const region = resolve(e);
      if (region !== hover?.region) setHover({ region, point: e.point.toArray() });
      document.body.style.cursor = "pointer";
    },
    onPointerOut: () => {
      setHover(null);
      document.body.style.cursor = "";
    },
    onClick: (e) => {
      e.stopPropagation();
      onPickRegion(resolve(e));
    },
  } : {});
  useEffect(() => () => { document.body.style.cursor = ""; }, []);

  // On-demand loop: the first frame can land before layout gives the canvas its size.
  useEffect(() => {
    let n = 0;
    let id = 0;
    const tick = () => {
      invalidate();
      n += 1;
      if (n < 3) id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [invalidate]);

  useEffect(() => () => {
    Object.values(geo).forEach((g) => g.dispose());
    Object.values(mats).forEach((m) => m.dispose());
    torsoTex.dispose();
    sleeveTex.dispose();
    sleeveTexL.dispose();
  }, [geo, mats, torsoTex, sleeveTex, sleeveTexL]);

  return (
    <group position={[0, -0.05, 0]} scale={uniform.cut === "goalie" ? [1.12, 1.04, 0.7] : [1, 1, 0.62]}>
      <mesh geometry={geo.torso} material={mats.torso} {...bind((e) => torsoRegion(e.uv))} {...placeBind(uvToTorso)} />
      {uniform.fight_strap ? (
        <mesh position={[0, -0.84, -0.66]} {...bind(() => "collar_color")}>
          <boxGeometry args={[0.12, 0.16, 0.02]} />
          <meshStandardMaterial color={uniform.fight_strap_color || uniform.collar_color} roughness={0.7} />
        </mesh>
      ) : null}
      <mesh geometry={geo.hem} material={mats.trim} position={[0, -0.78, 0]} rotation={[Math.PI / 2, 0, 0]} {...bind(() => "collar_color")} />
      <mesh geometry={geo.collar} material={mats.trim} position={[0, 0.8, 0]} rotation={[Math.PI / 2, 0, 0]} {...bind(() => "collar_color")} />
      {[-1, 1].map((side) => (
        <group key={side} position={[side * 0.42, 0.42, 0]} rotation={[0, 0, side * 0.62]} scale={uniform.cut === "goalie" ? [1.18, 1.02, 1.18] : 1}>
          {/* turned so the numbers, patch and artwork sit on the outside of each arm */}
          <mesh geometry={geo.sleeve} material={side > 0 ? mats.sleeveL : mats.sleeve} rotation={[0, side < 0 ? Math.PI : 0, 0]} scale={[1, 1, 1.25]}
            {...bind((e) => (e.uv && e.uv.y < 0.165 ? "cuff_color" : e.uv && e.uv.y < 0.47 ? "stripe_color" : side > 0 && uniform.sleeve_link === false ? "sleeve2" : "sleeve"))}
            {...placeBind((uv) => uvToSleeve(uv, side > 0 ? "l" : "r"))} />
          <mesh geometry={geo.cuff} material={mats.cuff} position={[0, -0.94, 0]} rotation={[Math.PI / 2, 0, 0]} scale={[1, 1.25, 1]} {...bind(() => "cuff_color")} />
        </group>
      ))}
      {pickable && hover ? (
        <Html position={hover.point} center zIndexRange={[20, 0]} style={{ pointerEvents: "none" }}>
          <span className="us3d-label">{REGION_LABEL[hover.region] || hover.region}</span>
        </Html>
      ) : null}
    </group>
  );
}

/** Studio lights that travel with the camera, so the side being looked at is always the lit side. */
function CameraLights() {
  const rig = useRef(null);
  useFrame(({ camera }) => { if (rig.current) rig.current.quaternion.copy(camera.quaternion); });
  return (
    <group ref={rig}>
      <directionalLight position={[2.2, 2.6, 4]} intensity={1.7} />
      <directionalLight position={[-4, 1, 1]} intensity={0.45} color="#dfe9ff" />
      <directionalLight position={[-1.5, 3, -4]} intensity={1.5} />
    </group>
  );
}

const VIEW_ANGLE = { front: 0, side: Math.PI / 2, back: Math.PI };

function ViewRig({ view, autoRotate, lockRotate = false }) {
  const controls = useRef(null);
  const invalidate = useThree((s) => s.invalidate);
  const camera = useThree((s) => s.camera);
  const aspect = useThree((s) => s.size.width / Math.max(1, s.size.height));
  // Step back on narrow stages so the sleeves never run off the sides.
  const fit = Math.max(3.4, 3.4 * (1.12 / Math.max(0.3, aspect)));
  useEffect(() => {
    camera.position.setLength(fit);
    camera.updateProjectionMatrix();
    controls.current?.update();
    invalidate();
  }, [camera, fit, invalidate]);
  useEffect(() => {
    const c = controls.current;
    if (!c || view == null) return;
    // Go straight there: with damping on, the turn crawls on an on-demand canvas.
    c.enableDamping = false;
    c.setAzimuthalAngle(VIEW_ANGLE[view] ?? 0);
    c.update();
    c.enableDamping = true;
    invalidate();
  }, [view, invalidate]);
  return (
    <OrbitControls
      ref={controls}
      enablePan={false}
      enableDamping
      dampingFactor={0.09}
      autoRotate={!!autoRotate && !lockRotate}
      enableRotate={!lockRotate}
      autoRotateSpeed={1.6}
      minDistance={2.2}
      maxDistance={Math.max(5, fit * 1.3)}
      minPolarAngle={Math.PI * 0.3}
      maxPolarAngle={Math.PI * 0.62}
    />
  );
}

export default function UniformStudio3D({
  uniform, crest, crestFallbackSrc, preview, view = "front", height = 420,
  onPickRegion, activeRegion, autoRotate = false, pixel = false, shadow = true, library = null,
  placeArt = null, onPlaceArt = null,
}) {
  const uni = useMemo(() => (uniform && library && library.length ? { ...uniform, __lib: library } : uniform), [uniform, library]);
  if (!uniform) return null;
  return (
    <div className={`lh-studio-canvas us3d ${pixel ? "is-pixel" : ""} ${onPickRegion ? "is-pickable" : ""}`} style={{ height }}>
      <Canvas
        frameloop={autoRotate ? "always" : "demand"}
        dpr={pixel ? 0.38 : [1, 1.5]}
        gl={{ antialias: !pixel, alpha: true, powerPreference: "default", preserveDrawingBuffer: true }}
        camera={{ position: [0, 0.1, 3.4], fov: 38, near: 0.1, far: 20 }}
        flat
      >
        <hemisphereLight args={["#ffffff", "#aab6d6", 1.35]} />
        <ambientLight intensity={0.55} />
        <CameraLights />
        <Jersey uniform={uni} crest={crest} crestFallbackSrc={crestFallbackSrc} preview={preview} onPickRegion={onPickRegion} activeRegion={activeRegion}
          placeArt={placeArt} onPlaceArt={onPlaceArt} />
        {shadow ? <ContactShadows position={[0, -0.92, 0]} opacity={0.5} scale={3.6} blur={2.2} far={1.6} frames={1} /> : null}
        <ViewRig view={view} autoRotate={autoRotate} lockRotate={!!placeArt} />
      </Canvas>
    </div>
  );
}
