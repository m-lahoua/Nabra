import json
import re
import unicodedata
from pathlib import Path


# Load the production negation configuration
CONFIG_PATH = Path(__file__).resolve().parent / "negation_config.json"

# Load normalization and negation rules once
with open(CONFIG_PATH, encoding="utf-8") as file:
    CONFIG = json.load(file)


def normalize_darija(text: str) -> str:
    """Standardize spelling variations for negation detection."""

    # Standardize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Apply targeted spelling replacements
    for pattern, replacement in CONFIG["normalization_rules"].items():
        text = re.sub(pattern, replacement, text)

    # Remove redundant whitespace
    return re.sub(r"\s+", " ", text).strip()


def detect_negated_sentiment(text: str) -> str | None:
    """Return a sentiment override when an explicit rule matches."""

    # Normalize spelling before detecting negation
    text = normalize_darija(text)

    # Avoid overriding long or complex sentences
    if len(text.split()) > CONFIG["max_rule_words"]:
        return None

    # Exclude questions and potentially ambiguous expressions
    if re.search(CONFIG["exclusion_pattern"], text):
        return None

    # Identify matching sentiment rules
    matches = {
        label
        for label, patterns in CONFIG["negation_rules"].items()
        if any(re.search(pattern, text) for pattern in patterns)
    }

    # Return a sentiment only when matching rules agree
    return next(iter(matches)) if len(matches) == 1 else None