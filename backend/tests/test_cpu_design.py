"""CPU clubs redraw their own look. The Original Six never do."""

from types import SimpleNamespace

from services.legacy_hall import (
    apply_cpu_relocation_rebrand,
    current_identity,
    ensure_legacy,
    run_cpu_design_season,
)


class _Roll:
    def __init__(self, p=0.0):
        self.p = p

    def random(self):
        return self.p

    def choice(self, seq):
        return list(seq)[0]


def _team(tid, abbr, city, name):
    return SimpleNamespace(
        team_id=tid, id=tid, abbreviation=abbr, abbr=abbr, city=city, name=name, team_name=name,
    )


def _session(teams, p=0.0, year=2030):
    return SimpleNamespace(
        sim=SimpleNamespace(rng=_Roll(p), league=SimpleNamespace(teams=list(teams))),
        team_by_id={t.team_id: t for t in teams},
        user_team_id="USER",
        season_calendar_year=year,
        legacy=None,
        league_governance={"relocations": []},
        season_history=[],
        player_season_archive={},
    )


def _version(session, tid):
    return int(session.legacy["franchises"][tid]["current_version"])


def test_original_six_stay_put_while_another_club_unveils():
    bos = _team("BOS", "BOS", "Boston", "Bruins")
    sea = _team("SEA", "SEA", "Seattle", "Kraken")
    user = _team("USER", "USR", "Dallas", "Stars")
    session = _session([bos, sea, user], p=0.0)
    unveiled = run_cpu_design_season(session)
    assert _version(session, "BOS") == 1
    assert current_identity(session, "BOS").get("use_custom_crest") is False
    assert _version(session, "USER") == 1
    assert _version(session, "SEA") == 2
    ident = current_identity(session, "SEA")
    assert ident.get("use_custom_crest") is True
    assert ident["arena"].get("customized") is True
    assert sea._club_look["gate_mult"] > 0
    assert any(row["team_id"] == "SEA" for row in unveiled)


def test_a_quiet_offseason_leaves_the_league_alone():
    sea = _team("SEA", "SEA", "Seattle", "Kraken")
    dal = _team("DAL", "DAL", "Dallas", "Stars")
    session = _session([sea, dal], p=0.99)
    assert run_cpu_design_season(session) == []
    assert _version(session, "SEA") == 1
    assert _version(session, "DAL") == 1


def test_a_relocation_rebrands_and_does_not_repeat():
    bos = _team("BOS", "BOS", "Boston", "Bruins")
    sea = _team("SEA", "HOU", "Houston", "Kraken")
    dal = _team("DAL", "DAL", "Dallas", "Stars")
    session = _session([bos, sea, dal], p=0.99, year=2030)
    ensure_legacy(session)
    for tid in ("SEA", "DAL"):
        session.legacy["franchises"][tid]["last_cpu_design_season"] = 2029
    session.league_governance["relocations"] = [
        {"season": 2030, "team_id": "SEA"},
        {"season": 2030, "team_id": "BOS"},
    ]
    unveiled = run_cpu_design_season(session)
    assert [row["team_id"] for row in unveiled] == ["SEA"]
    ident = current_identity(session, "SEA")
    assert ident["name"].startswith("Houston")
    assert ident["abbreviation"] == "HOU"
    assert ident.get("use_custom_crest") is True
    # team.name is the nickname next to team.city (the full name was written into
    # team.name before, so labels read "Houston Houston ...").
    assert sea.city == "Houston"
    assert str(sea.full_name).startswith("Houston")
    assert not str(sea.name).startswith("Houston")
    assert _version(session, "BOS") == 1
    assert _version(session, "DAL") == 1
    again = apply_cpu_relocation_rebrand(session, sea)
    assert again is None
    assert _version(session, "SEA") == 2
