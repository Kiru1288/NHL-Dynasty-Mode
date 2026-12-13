"""An applied Design Studio look moves home ice and the gate."""

from services.legacy_hall import club_look_effects


def test_a_strong_look_helps_and_a_weak_one_hurts():
    arena = {"capacity": 21000, "roof": "dome", "lights": "show", "customized": True, "name": "The Barn"}
    hot = club_look_effects(
        {"use_custom_crest": True, "arena": arena, "colors": {"primary": "#112233"}},
        {"score": 92, "grade": "A", "verdict": "Instant classic", "notes": []},
    )
    cold = club_look_effects(
        {"use_custom_crest": False, "arena": {"capacity": 14000, "roof": "dome", "lights": "warm"}},
        {"score": 40, "grade": "D", "verdict": "Roasted", "notes": []},
    )
    assert hot["home_edge"] > 0.1
    assert cold["home_edge"] < 0
    assert hot["gate_mult"] > 1.02
    assert cold["gate_mult"] < 1
    assert hot["arena_name"] == "The Barn"
    assert cold["arena_name"] == ""
