"""From Nabra, run python -m sentiment.inference.compare_models [--smoke]."""
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "models"
REVIEWS = ROOT / "darija_reviews"


def clean_review(text):
    """Reproduce the Darija Reviews text cleanup before either Reviews model."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", " ", text)
    text = re.sub(r"\bه{3,}\b", " ", text)
    text = re.sub(r"([^\W\d_])\1{2,}", r"\1", text)
    text = re.sub(r"([!?؟.,،])\1+", r"\1", text)
    return " ".join(text.split())


def experimental_input(text, config):
    # Enable both experimental steps only for the fourth comparison row.
    for pattern, replacement in config["normalization_rules"].items():
        text = re.sub(pattern, replacement, text)
    text = " ".join(text.split())
    if (len(text.split()) > config["max_rule_words"]
            or re.search(config["exclusion_pattern"], text)):
        return text, None

    # Conflicting or absent rules leave the ensemble in control.
    matches = {label for label, patterns in config["negation_rules"].items()
               if any(re.search(pattern, text) for pattern in patterns)}
    return text, next(iter(matches)) if len(matches) == 1 else None


def main():
    import joblib
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from .predict import SentimentClassifier
    from .preprocessing import preprocess_text

    # Test the actual Python behavior independently of PowerShell's file encoding.
    if preprocess_text("م\u0640زيان") != "مزيان":
        raise ValueError(r'In preprocessing.py use text = text.replace("\u0640", "")')

    # Detect missing LFS downloads before loading either transformer.
    for folder in (ROOT / "mdmd", REVIEWS):
        path = folder / "darijabert_final" / "model.safetensors"
        if not path.is_file() or path.stat().st_size < 1024:
            raise FileNotFoundError(f"Missing weights or Git LFS pointer: {path}")

    # Reuse the production MDMD classifier unchanged. Load each model once.
    mdmd = SentimentClassifier()
    lr = joblib.load(REVIEWS / "baseline_model.joblib")
    path = REVIEWS / "darijabert_final"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    bert = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True
    ).to(mdmd.device).eval()
    cfg = json.loads((REVIEWS / "ensemble_config.json").read_text(encoding="utf-8"))
    rules = json.loads((REVIEWS / "inference_config.json").read_text(encoding="utf-8"))
    labels = cfg["class_order"]
    a, b = cfg["darijabert_weight"], cfg["logistic_regression_weight"]
    if (list(lr.classes_) != [0, 1, 2]
            or [bert.config.id2label[i] for i in range(3)] != labels
            or not np.isclose(a + b, 1) or min(a, b) < 0):
        raise ValueError("Check model class order and ensemble weights.")

    def show(name, scores):
        i = int(scores.argmax())
        print(f"{name:<23} {labels[i]:<9} {scores[i]:.2%}")

    @torch.inference_mode()
    def compare(raw):
        text = clean_review(raw)
        if not text or not any(c.isalnum() for c in text):
            print("Enter a sentence containing words or numbers.")
            return
        normalized, rule = experimental_input(text, rules)
        # Batch the two variants only when normalization changes the review.
        batch = [text] if normalized == text else [text, normalized]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=96,
                           return_tensors="pt").to(mdmd.device)
        bert_p = torch.softmax(bert(**inputs).logits.float(), dim=1).cpu().numpy()
        lr_p = lr.predict_proba(batch)
        ensemble = a * bert_p + b * lr_p
        result = mdmd.predict(raw)
        # Apply semantic negation rules to the MDMD prediction
        # Preserve the original model prediction when no rule matches
        enhanced_mdmd = rule if rule is not None else result["sentiment"]
        print(f"\nInput: {raw}")
        if normalized != text:
            print(f"Normalized: {normalized}")
        print(f"{'MDMD DarijaBERT':<23} {result['sentiment']:<9} {result['confidence']:.2%}")
        # Display the enhanced MDMD prediction
        if rule is not None:
            print(f"{'MDMD + inference':<23} {enhanced_mdmd:<9} rule applied")
        else:
            print(f"{'MDMD + inference':<23} {enhanced_mdmd:<9} "
          f"{result['confidence']:.2%}")
        show("Reviews LR", lr_p[0])
        show("Reviews ensemble", ensemble[0])
        if rule is None:
            show("Ensemble + inference", ensemble[-1])
        else:
            # A rule has no model confidence of its own.
            print(f"{'Ensemble + inference':<23} {rule:<9} rule applied")

    print(f"Device: {mdmd.device} | Reviews weights: BERT {a:.0%}, LR {b:.0%}")
    if "--smoke" in sys.argv:
        for raw in ("هاد المنتوج زوين بزاف", "معجبنيش المطعم", "الثمن هو 200 درهم"):
            compare(raw)
        return
    while True:
        try:
            raw = input("\nDarija (q to quit)> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if raw.lower() in {"q", "quit", "exit"}:
            break
        compare(raw)


if __name__ == "__main__":
    main()
