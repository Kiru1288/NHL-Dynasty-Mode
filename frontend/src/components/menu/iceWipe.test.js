import { iceWipe } from "./iceWipe";
import { named } from "./MainMenu";

test("without a canvas the next screen still opens", () => {
  const go = jest.fn();
  iceWipe({ title: "New franchise", go });
  expect(go).toHaveBeenCalledTimes(1);
  expect(document.querySelector("canvas")).toBeNull();
});

test("old saves that only knew a club number get its name back", () => {
  expect(named({ team: "7" })).toMatchObject({ abbr: "TOR", team: "Toronto Maple Leafs" });
  expect(named({ team: "99" }).team).toBe("");
  expect(named({ team: "Utah Mammoth", abbr: "UTA" })).toEqual({ team: "Utah Mammoth", abbr: "UTA" });
});
