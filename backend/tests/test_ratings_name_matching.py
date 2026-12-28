"""Real players must get the rating the file gives them, however the name is typed."""
from services.dynasty_ratings_parser import entry_from_pay, load_dynasty_ratings_registry, normalize_player_name, same_first_name


def test_curly_apostrophe_is_the_same_name():
    assert normalize_player_name("K’Andre Miller") == normalize_player_name("K'Andre Miller")


def test_nicknames_match_but_other_people_do_not():
    assert same_first_name("Jake", "Jacob") and same_first_name("Aliaksei", "Alexei")
    assert not same_first_name("Samuel", "Zachary")
    reg = load_dynasty_ratings_registry()
    assert reg.match_anywhere("Aliaksei Protas").raw_name == "Alexei Protas"
    assert reg.match_anywhere("Olen Zellweger") is not None
    assert reg.match_anywhere("Zachary Bolduc") is None


def test_unlisted_star_is_rated_from_his_contract():
    star = entry_from_pay("A Star", "CBJ", 13.8, 21, "C")
    assert star.chapters["overall"] >= 92 and star.chapters["potential"] > star.chapters["overall"]
    assert entry_from_pay("Depth", "CBJ", 0.9, 25, "C") is None
