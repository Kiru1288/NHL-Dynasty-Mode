import React from "react";
import { render } from "@testing-library/react";
import { EXTRA_KITS, SHAPES, STRIPE_SETS, backdropFor, bestInk, fixReadability, readability, roughnessFrom, shapeBox, shineOf, sleeveYokeReach } from "./jerseyKits";
import { contrastRatio } from "./crest";
import { JerseyFlat } from "./DesignStudio";

jest.mock("@react-three/fiber", () => ({ Canvas: () => null, useFrame: () => {}, useThree: () => null }));
jest.mock("@react-three/drei", () => ({ ContactShadows: () => null, Html: () => null, OrbitControls: () => null }));

const colors = { primary: "#C52032", secondary: "#000000", accent: "#C2912C", neutral: "#FFFFFF" };
const u = {
  body: "#C52032", sleeve: "#C52032", shoulder: "#000000", stripe: "double", stripe_color: "#000000", stripe_accent: "#C2912C", waist_stripe: true,
  collar: "v-neck", collar_color: "#000000", number_color: "#FFFFFF", number_outline: "#000000", name_color: "#FFFFFF", number_font: "block", nameplate: "arched", captain_letter: true,
};
const flat = (over = {}, props = {}) => render(<JerseyFlat u={{ ...u, ...over }} side="front" crest={null} logo={null} preview={{ name: "Smith", number: 19, letter: "C" }} uid="t" {...props} />).container;

test("preset sleeve and elbow stripes are clipped to their own sleeve on both sides", () => {
  ["front", "back"].forEach((side) => {
    const c = flat({ elbow_stripes: true }, { side });
    [-1, 1].forEach((s) => {
      const g = [...c.querySelectorAll(`g[clip-path="url(#dsj-t-${side}-s${s})"]`)];
      expect(g.filter((x) => x.querySelector("rect")).length).toBeGreaterThanOrEqual(2);
      expect(c.querySelector(`clipPath#dsj-t-${side}-s${s}`)).toBeTruthy();
    });
  });
});

test("artwork is clipped to the panel it sits on", () => {
  const c = flat({ art: [{ id: "x", kind: "star", side: "front", x: 90, y: 200, fill: "#FFFFFF" }, { id: "y", kind: "star", side: "sleeve_r", x: 0, y: -60, fill: "#FFFFFF" }] });
  expect(c.querySelector('g[clip-path="url(#dsj-t-front-t)"][pointer-events="none"] path')).toBeTruthy();
  expect(c.querySelector('g[clip-path="url(#dsj-t-front-sf-1)"] path')).toBeTruthy();
});

test("an old design with none of the newer fields still draws", () => {
  expect(flat({}, { side: "back" }).textContent).toContain("SMITH");
  expect(shineOf({})).toBe(31);
});

test("stripe sets, shapes and templates stay inside what the save accepts", () => {
  STRIPE_SETS.forEach((s) => {
    const gs = s.build(u, colors);
    expect(gs.map((g) => g.zone)).toEqual(["body", "sleeves"]);
    gs.forEach((g) => {
      expect(g.bands.length).toBeLessThanOrEqual(6);
      expect(Math.abs(g.angle)).toBeLessThanOrEqual(45);
      g.bands.forEach((b) => { expect(b.width).toBeGreaterThanOrEqual(1); expect(contrastRatio(b.color, u.body)).toBeGreaterThan(1.7); });
    });
  });
  SHAPES.forEach((s) => ["front", "back", "sleeve_l", "sleeve_r"].forEach((side) => s.make(side, "#FFFFFF", "#000000").forEach((a) => {
    expect(a.points.length).toBeGreaterThanOrEqual(3);
    expect(a.points.length).toBeLessThanOrEqual(16);
    expect(a.side).toBe(side);
  })));
  expect(shapeBox(SHAPES[0]).split(" ").map(Number).every(Number.isFinite)).toBe(true);
  EXTRA_KITS.forEach(([, , fn]) => expect(readability(fn({ ...u }, colors))).toEqual([]));
});

test("the readability fix moves lettering to a colour that can be saved", () => {
  const bad = { ...u, number_color: "#C52032", name_color: "#B01020", back_body: "#FFFFFF" };
  expect(readability(bad).map((p) => p.key)).toContain("number_color");
  expect(readability(bad)[0].blocks).toBe(true);
  const good = fixReadability(bad, colors);
  expect(contrastRatio(good.number_color, bad.body)).toBeGreaterThanOrEqual(2);
  expect(readability(good)).toEqual([]);
  expect(contrastRatio(bestInk("#FFFFFF", colors), "#FFFFFF")).toBeGreaterThan(4.4);
});

test("shine round-trips through fabric_roughness and the backdrop contrasts with the jersey", () => {
  [0, 31, 60, 100].forEach((v) => expect(shineOf({ fabric_roughness: roughnessFrom(v) })).toBe(v));
  expect(backdropFor("auto", { body: "#FFFFFF" }, colors).kind).toBe("dark");
  expect(backdropFor("auto", { body: "#0B0B0B" }, colors).kind).toBe("ice");
  expect(backdropFor("nonsense", { body: "#0B0B0B" }, colors).kind).toBe("ice");
  expect(sleeveYokeReach({ yoke_sleeves: true })).toBeGreaterThan(sleeveYokeReach({}));
});
