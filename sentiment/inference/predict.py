from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .preprocessing import preprocess_text


class SentimentClassifier:

    def __init__(self):

        # Locate the saved model independently of the working directory
        self.model_path = (
            Path(__file__).resolve().parents[1]
            / "models" / "mdmd" / "darijabert_final"
        )

        # Use GPU when available, otherwise use CPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load the fine-tuned model and its tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_path
        ).to(self.device)

        # Disable training-specific behavior such as dropout
        self.model.eval()

        # Retrieve sentiment labels from the saved configuration
        self.id2label = self.model.config.id2label

    @torch.inference_mode()
    def predict(self, text: str) -> dict:

        # Apply the same preprocessing used during training
        text = preprocess_text(text)

        # Reject empty transcriptions
        if not text:
            raise ValueError("Input text cannot be empty.")

        # Tokenize the input text
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        ).to(self.device)

        # Perform inference
        logits = self.model(**inputs).logits

        # Convert logits into class probabilities
        probabilities = torch.softmax(logits, dim=-1)[0]

        # Identify the most probable sentiment
        predicted_id = probabilities.argmax().item()

        # Return the prediction and class probabilities
        return {
            "sentiment": self.id2label[predicted_id],
            "confidence": probabilities[predicted_id].item(),
            "probabilities": {
                self.id2label[i]: probability.item()
                for i, probability in enumerate(probabilities)
            }
        }