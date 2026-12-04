from src.text_utils import handcrafted, normalize_text, turkish_lower


def test_turkish_lower_dotted_capital_i():
    assert turkish_lower("İdare EDER") == "idare eder"
    assert turkish_lower("IŞIK") == "ışık"


def test_normalize_collapses_repeats_and_spaces():
    assert normalize_text("SÜPEEEER   KALİTE") == "süpeer kalite"


def test_handcrafted_features():
    wc, excl, upper, emoji, neg = handcrafted("Ürün GÜZEL değil!! 😊")
    assert wc == 4 and excl == 2 and emoji == 1 and neg >= 1
    assert 0 < upper <= 1
