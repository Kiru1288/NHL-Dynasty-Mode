import { expandAliases } from "./api";

test("repeated blocks come back under every name", () => {
  const board = [{ key: "p1" }, { key: "p2" }];
  const out = expandAliases({
    draft: { public_draft_board: board, draft_class_rankings: { class_strength: "deep" }, overall_pick: 4 },
    state: { phase: "offseason" },
    _aliases: [
      [["draft", "draft_class_rankings", "entries"], ["draft", "public_draft_board"]],
      [["state", "draft"], ["draft"]],
    ],
  });
  expect(out).toEqual({
    draft: {
      public_draft_board: board,
      draft_class_rankings: { class_strength: "deep", entries: board },
      overall_pick: 4,
    },
    state: {
      phase: "offseason",
      draft: {
        public_draft_board: board,
        draft_class_rankings: { class_strength: "deep", entries: board },
        overall_pick: 4,
      },
    },
  });
});

test("responses without aliases pass through untouched", () => {
  const plain = { teams: [1, 2] };
  expect(expandAliases(plain)).toBe(plain);
  expect(expandAliases(null)).toBe(null);
  expect(expandAliases("text")).toBe("text");
});
