from types import SimpleNamespace

from services.prospect_ledger import _age


def _prospect(age, birth_date="", **ident):
    return SimpleNamespace(identity=SimpleNamespace(age=age, **ident), birth_date=birth_date)


def test_age_follows_birth_date_not_stale_identity_age():
    # Identity age is only bumped at rollover; on Dec 2 a Nov-born player is a year older.
    p = _prospect(17, birth_date="2008-11-20")
    assert _age(p, "2026-12-02") == 18


def test_age_before_birthday_in_calendar_year():
    p = _prospect(18, birth_date="2008-12-20")
    assert _age(p, "2026-12-02") == 17


def test_age_from_birth_fields_on_identity():
    p = _prospect(16, birth_year=2009, birth_month=3, birth_day=4)
    assert _age(p, "2026-12-02") == 17


def test_age_falls_back_to_identity_without_birth_data():
    assert _age(_prospect(19), "2026-12-02") == 19
    assert _age(_prospect(19, birth_date="2007-01-01")) == 19
