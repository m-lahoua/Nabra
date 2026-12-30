import re
import unicodedata


def preprocess_text(text: str) -> str:
    """Normalize input text using the MDMD training preprocessing."""

    # Standardize Unicode character representations
    text = unicodedata.normalize("NFKC", text)

    # Remove Arabic diacritics (Tashkeel)
    text = re.sub(r"[\u064B-\u0652\u0670]", "", text)

    # Remove Tatweel (character elongation symbol)
    text = text.replace("ـ", "")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text