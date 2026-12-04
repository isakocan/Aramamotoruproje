"""Türkçe metin yardımcıları."""
from __future__ import annotations

import re
import unicodedata

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐❤]")
REPEAT_RE = re.compile(r"(.)\1{2,}")
SPACE_RE = re.compile(r"\s+")
TR_CHARS_RE = re.compile("[çğıöşüÇĞİÖŞÜ]")
NEGATION_RE = re.compile(
    r"\b(değil|degil|yok|hiç|hic|asla|maalesef|olmamış|olmamis|etmiyorum|etmem|beğenmedim|begenmedim)\b"
    r"|\w+(m[ae]d[ıiuü]m?|m[ae]z|m[ae]y[ıiuü]p)\b"
)
STOPWORDS = {
    "ve", "bir", "bu", "da", "de", "için", "ile", "çok", "ama", "gibi", "daha", "o", "şu", "ben", "biz",
    "sen", "siz", "mi", "mı", "mu", "mü", "ki", "ya", "veya", "en", "her", "ne", "diye", "kadar", "olarak",
}


def turkish_lower(s: str) -> str:
    """Python'un lower()'ı 'İ' harfini 'i̇' (i + nokta) yapar; Türkçe kurala göre düzeltir."""
    return s.replace("İ", "i").replace("I", "ı").lower()


def normalize_text(s: str, lowercase: bool = True, collapse_repeats: bool = True) -> str:
    s = unicodedata.normalize("NFC", str(s))
    if lowercase:
        s = turkish_lower(s)
    if collapse_repeats:
        s = REPEAT_RE.sub(r"\1\1", s)
    return SPACE_RE.sub(" ", s).strip()


def handcrafted(raw: str) -> list[float]:
    """Ham (orijinal) metinden 5 basit özellik."""
    letters = [c for c in raw if c.isalpha()]
    upper_ratio = sum(c.isupper() for c in letters) / max(1, len(letters))
    return [
        float(len(raw.split())),                 # kelime sayısı
        float(raw.count("!")),                    # ünlem
        float(upper_ratio),                       # büyük harf oranı
        float(len(EMOJI_RE.findall(raw))),        # emoji
        float(len(NEGATION_RE.findall(turkish_lower(raw)))),  # olumsuzluk ifadesi
    ]


HANDCRAFTED_NAMES = ["hc_word_count", "hc_exclamations", "hc_upper_ratio", "hc_emojis", "hc_negations"]
