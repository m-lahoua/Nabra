"""Optional DODa accuracy check. Accept dataset access and sign in first."""
import argparse
import re
import unicodedata
from datasets import load_dataset
from jiwer import wer, cer
from app import Recognizer, transcribe, SR
import numpy as np


def normalize(text):
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[ـً-ٰٟ]", "", text)
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    rows = load_dataset("atlasia/DODa-audio-dataset", split="train",
                        streaming=True, token=True)
    model = Recognizer()
    refs, preds = [], []
    for row in rows.take(args.count):
        ref = normalize(row["darija_Arab_new"] or "")
        if not ref:
            continue
        audio = row["audio"]
        if audio["sampling_rate"] != SR:
            raise ValueError("Expected DODa audio at 16 kHz")
        wav = np.asarray(audio["array"], dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=0)
        pred = transcribe(wav, model)
        print(f"Reference  {ref}\nPredicted  {pred}\n")
        refs.append(ref)
        preds.append(normalize(pred))
    if not refs:
        raise ValueError("No usable references")
    print(f"{len(refs)} clips, normalized WER {wer(refs,preds):.2%}, CER {cer(refs,preds):.2%}")
