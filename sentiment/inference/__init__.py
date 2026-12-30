# Expose the sentiment classifier as the public interface
from .predict import SentimentClassifier

__all__ = ["SentimentClassifier"]