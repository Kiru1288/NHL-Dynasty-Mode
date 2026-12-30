/* 478 points in 3D on a headshot, worked out on this computer by MediaPipe (files in public/face). */

import { sheet } from "./sheet";

const HOME = `${process.env.PUBLIC_URL || ""}/face`;
let engine = null;

function start() {
  if (!engine) {
    engine = import("@mediapipe/tasks-vision").then(({ FaceLandmarker }) => FaceLandmarker.createFromOptions(
      { wasmLoaderPath: `${HOME}/vision_wasm_internal.js`, wasmBinaryPath: `${HOME}/vision_wasm_internal.wasm` },
      { baseOptions: { modelAssetPath: `${HOME}/face_landmarker.task`, delegate: "CPU" }, runningMode: "IMAGE", numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true },
    )).catch((e) => { engine = null; throw e; });
  }
  return engine;
}

/** picture = image or canvas, square. Points come back in picture widths, y down, z towards the camera negative. */
export async function facePoints(picture) {
  const mp = await start();
  const N = 768; const cv = sheet(N, N);
  const x = cv.getContext("2d"); x.fillStyle = "#8d949e"; x.fillRect(0, 0, N, N); x.imageSmoothingQuality = "high";
  // the head is a small part of a headshot: hand over just that part, so the points land finer
  const W = picture.naturalWidth || picture.width;
  const look = (box) => { x.fillRect(0, 0, N, N); x.drawImage(picture, box.x * W, box.y * W, box.s * W, box.s * W, 0, 0, N, N); const g = mp.detect(cv); return g.faceLandmarks?.length ? { g, box, at: g.faceLandmarks[0].map((p) => [box.x + p.x * box.s, box.y + p.y * box.s, p.z * box.s]) } : null; };
  let first = null; for (const box of [{ x: 0.18, y: 0.02, s: 0.64 }, { x: 0, y: 0, s: 1 }, { x: 0.25, y: 0.1, s: 0.5 }]) { first = look(box); if (first) break; }
  if (!first) return null;
  // look again from close by, twice, and take the middle: the jaw, nose and lips land truer than from one look
  const xs = first.at.map((p) => p[0]); const ys = first.at.map((p) => p[1]); const [l, r1, t, b] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]; const tall = Math.max(r1 - l, b - t);
  const looks = [first, ...[1.5, 1.8].map((k) => look({ x: (l + r1) / 2 - (tall * k) / 2, y: (t + b) / 2 - (tall * k) / 2, s: tall * k }))].filter(Boolean); const r = first.g;
  return {
    points: first.at.map((_, i) => [0, 1, 2].map((k) => looks.reduce((s, q) => s + q.at[i][k], 0) / looks.length)),
    matrix: r.facialTransformationMatrixes?.[0]?.data ? Array.from(r.facialTransformationMatrixes[0].data) : null,
    shapes: Object.fromEntries((r.faceBlendshapes?.[0]?.categories || []).map((c) => [c.categoryName, c.score])),
  };
}
