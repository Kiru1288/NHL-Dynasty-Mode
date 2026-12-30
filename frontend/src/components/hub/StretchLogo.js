import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { useFrame, useThree } from "@react-three/fiber";

/* The club crest on the wall, made of rubber. Grab any part, pull it, let go: it snaps back and wobbles.
   A click pokes it. Everything is one sheet of points, moved by up to five pulls at once. */

const SIZE = 1.0; const CELLS = 44; const REACH = 0.3; const MOST = 0.85; const DEEP = 7;
const INK = "#15112b";

function makeSheet() {
  const g = new THREE.PlaneGeometry(SIZE, SIZE, CELLS, CELLS);
  const p = g.attributes.position; p.setUsage(THREE.DynamicDrawUsage);
  for (let i = 0; i < p.count; i += 1) p.setZ(i, 0.1 * Math.max(0, 1 - (p.getX(i) ** 2 + p.getY(i) ** 2) / 0.36));   // it bulges a little
  g.userData.rest = p.array.slice();
  return g;
}

export default function StretchLogo({ texture, position = [0, 0, 0], scale = 1, accent = "#c8102e", calm = false, children = null }) {
  const root = useRef(null); const lean = useRef(null);
  const pulls = useRef([]); const held = useRef(null); const off = useRef(null);
  const [over, setOver] = useState(false);
  const { camera, gl, invalidate } = useThree();
  const controls = useThree((s) => s.controls);
  const sheet = useMemo(makeSheet, []);
  useEffect(() => () => { sheet.dispose(); off.current?.(); }, [sheet]);
  useEffect(() => { gl.domElement.style.cursor = over ? "grab" : ""; return () => { gl.domElement.style.cursor = ""; }; }, [over, gl]);

  // it says hello once, so you see that it moves
  useEffect(() => {
    if (calm || !texture) return undefined;
    const t = setTimeout(() => { pulls.current.push({ x: 0.1, y: 0.2, p: new THREE.Vector3(), v: new THREE.Vector3(1.6, 3.2, 3) }); invalidate(); }, 900);
    return () => clearTimeout(t);
  }, [texture, calm, invalidate]);

  /** Where the pointer is on the logo's own plane. */
  const spot = (e) => {
    const r = gl.domElement.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
    const inv = root.current.matrixWorld.clone().invert(); ray.ray.applyMatrix4(inv);
    const t = -ray.ray.origin.z / ray.ray.direction.z;
    return ray.ray.origin.addScaledVector(ray.ray.direction, t);
  };

  const grab = (e) => {
    e.stopPropagation();
    if (held.current || (e.button != null && e.button > 0)) return;
    const at = spot(e.nativeEvent || e);
    const q = { x: at.x, y: at.y, p: new THREE.Vector3(), v: new THREE.Vector3(), to: new THREE.Vector3(0, 0, 0.12) };
    pulls.current = [...pulls.current.slice(-4), q]; held.current = q;
    if (controls) controls.enabled = false;                // the room must not turn while you pull
    gl.domElement.style.cursor = "grabbing";
    const move = (m) => {
      const n = spot(m); const d = new THREE.Vector3(n.x - q.x, n.y - q.y, 0); const l = d.length();
      if (l > 0.001) d.multiplyScalar((MOST * Math.tanh(l / MOST)) / l);   // rubber: the further, the harder
      q.to.set(d.x, d.y, 0.12 + Math.min(0.3, l * 0.4)); q.far = Math.max(q.far || 0, l); invalidate();
    };
    const drop = () => {
      off.current?.(); off.current = null; held.current = null;
      if (!q.far || q.far < 0.02) q.v.set(0, 0, -7);       // a poke
      q.to = null;
      if (controls) controls.enabled = true;
      gl.domElement.style.cursor = "grab"; invalidate();
    };
    window.addEventListener("pointermove", move); window.addEventListener("pointerup", drop); window.addEventListener("pointercancel", drop); window.addEventListener("blur", drop);
    off.current = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", drop); window.removeEventListener("pointercancel", drop); window.removeEventListener("blur", drop); };
    invalidate();
  };
  useEffect(() => () => { if (held.current && controls) controls.enabled = true; }, [controls]);

  useFrame((state, delta) => {
    const dt = Math.min(0.033, delta);
    const list = pulls.current;
    if (lean.current) {
      const tx = calm ? 0 : -state.pointer.y * 0.16; const ty = calm ? 0 : state.pointer.x * 0.26;
      lean.current.rotation.x += (tx - lean.current.rotation.x) * 0.08; lean.current.rotation.y += (ty - lean.current.rotation.y) * 0.08;
    }
    if (!list.length) return;
    for (const q of list) {
      if (q.to) { q.v.copy(q.p); q.p.lerp(q.to, 1 - Math.exp(-22 * dt)); q.v.subVectors(q.p, q.v).divideScalar(Math.max(dt, 0.001)).clampLength(0, 6); }
      else for (let k = 0; k < 3; k += 1) { const h = dt / 3; q.v.addScaledVector(q.p, -210 * h).multiplyScalar(Math.exp(-(calm ? 28 : 4.6) * h)); q.p.addScaledVector(q.v, h); }
    }
    pulls.current = list.filter((q) => q.to || q.p.lengthSq() + q.v.lengthSq() * 0.004 > 0.00002);
    const pos = sheet.attributes.position; const a = pos.array; const rest = sheet.userData.rest;
    for (let i = 0; i < a.length; i += 3) {
      let x = rest[i]; let y = rest[i + 1]; let z = rest[i + 2];
      for (const q of pulls.current) {
        const d2 = (rest[i] - q.x) ** 2 + (rest[i + 1] - q.y) ** 2; const w = 0.9 * Math.exp(-d2 / (2 * REACH * REACH)) + 0.1;
        x += q.p.x * w; y += q.p.y * w; z += q.p.z * w;
      }
      a[i] = x; a[i + 1] = y; a[i + 2] = z;
    }
    pos.needsUpdate = true;
    invalidate();
  });

  return (
    <group ref={root} position={position} scale={[scale, scale, scale]}>
      <mesh position={[0.045, -0.05, -0.07]} raycast={() => null}><circleGeometry args={[0.72, 64]} /><meshBasicMaterial color={INK} toneMapped={false} /></mesh>
      <mesh position={[0, 0, -0.05]} raycast={() => null}><circleGeometry args={[0.72, 64]} /><meshBasicMaterial color={INK} toneMapped={false} /></mesh>
      <mesh position={[0, 0, -0.045]} raycast={() => null}><circleGeometry args={[0.68, 64]} /><meshBasicMaterial color={accent} toneMapped={false} /></mesh>
      <mesh position={[0, 0, -0.04]} raycast={() => null}><circleGeometry args={[0.61, 64]} /><meshBasicMaterial color="#ffffff" toneMapped={false} /></mesh>
      <mesh visible={false} position={[0, 0, 0.02]} onPointerDown={grab} onClick={(e) => e.stopPropagation()} onPointerOver={(e) => { e.stopPropagation(); setOver(true); }} onPointerOut={() => setOver(false)}>
        <circleGeometry args={[0.7, 32]} /><meshBasicMaterial />
      </mesh>
      <group ref={lean}>
        {texture ? (
          <>
            {Array.from({ length: DEEP }, (_, i) => (
              <mesh key={i} geometry={sheet} position={[0, 0, 0.012 * i]} raycast={() => null} frustumCulled={false}>
                <meshBasicMaterial map={texture} color={INK} alphaTest={0.45} toneMapped={false} side={THREE.DoubleSide} />
              </mesh>
            ))}
            <mesh geometry={sheet} position={[0, 0, 0.012 * DEEP]} raycast={() => null} frustumCulled={false}>
              <meshBasicMaterial map={texture} transparent alphaTest={0.04} toneMapped={false} side={THREE.DoubleSide} />
            </mesh>
          </>
        ) : children}
      </group>
    </group>
  );
}
