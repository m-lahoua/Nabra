from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .preprocessing import preprocess_text
from .negation import detect_negated_sentiment


class SentimentClassifier:

    def __init__(self):

        # Locate the fine-tuned MDMD DarijaBERT model
        self.model_path = (
            Path(__file__).resolve().parents[1]
            / "models" / "mdmd" / "darijabert_final"
        )

        # Use GPU when available
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load the tokenizer and trained model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path
        ).to(self.device)

        # Disable dropout during inference
        self.model.eval()

        # Retrieve sentiment labels
        self.id2label = self.model.config.id2label

    @torch.inference_mode()
    def predict(self, text: str) -> dict:

        # Apply the original MDMD preprocessing
        text = preprocess_text(text)

        # Reject empty transcriptions
        if not text:
            raise ValueError("Input text cannot be empty.")

        # Tokenize the input sentence
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        ).to(self.device)

        # Generate model predictions
        logits = self.model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

        # Retrieve the original model prediction
        predicted_id = probabilities.argmax().item()
        model_sentiment = self.id2label[predicted_id]

        # Detect explicit negated sentiment expressions
        rule_sentiment = detect_negated_sentiment(text)

        # Apply the negation rule when available
        final_sentiment = rule_sentiment or model_sentiment

        # Return the final decision and original model probabilities
        return {
            "sentiment": final_sentiment,
            "confidence": (
                probabilities[predicted_id].item()
                if rule_sentiment is None else None
            ),
            "source": "rule" if rule_sentiment else "model",
            "model_sentiment": model_sentiment,
            "probabilities": {
                self.id2label[i]: probability.item()
                for i, probability in enumerate(probabilities)
            }
        }