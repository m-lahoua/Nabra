from .predict import SentimentClassifier


def main():

    # Load the sentiment classifier once
    classifier = SentimentClassifier()

    print("Device:", classifier.device)

    # Define test sentences covering different sentiment patterns
    samples = [
        # Positive sentiment
        ("هاد المنتوج زوين بزاف", "positive"),
        ("عجباتني الخدمة ديالكم", "positive"),

        # Negative sentiment
        ("الماكلة خايبة بزاف", "negative"),
        ("كرهت هاد البلاصة", "negative"),

        # Neutral sentiment
        ("الثمن هو 200 درهم", "neutral"),
        ("غدا غادي نمشي للرباط", "neutral"),

        # Negated sentiment
        ("معجبنيش المطعم", "negative"),
        ("الخدمة ماشي مزيانة", "negative"),
        ("هاد الفيلم ماشي خايب", "positive"),

        # Neutral negation
        ("الامتحان ماشي غدا", "neutral"),
        ("ما شريتش الحليب", "neutral"),
    ]

    correct = 0

    # Evaluate each test sentence
    for text, expected in samples:

        result = classifier.predict(text)

        # Retrieve the final sentiment and decision source
        sentiment = result["sentiment"]
        confidence = result["confidence"]

        # Handle rule-based predictions without confidence scores
        confidence_display = (
            f"{confidence:.2%}" if confidence is not None else "N/A"
        )

        # Check prediction correctness
        is_correct = sentiment == expected
        correct += int(is_correct)

        # Display inference results
        print(f"\nText: {text}")
        print(f"Expected: {expected}")
        print(f"Prediction: {sentiment}")
        print(f"Confidence: {confidence_display}")
        print(f"Source: {result['source']}")
        print(f"Status: {'PASS' if is_correct else 'FAIL'}")

    # Display the overall functional test results
    print(f"\nCorrect predictions: {correct}/{len(samples)}")
    print(f"Diagnostic accuracy: {correct / len(samples):.2%}")


# Run tests only when executed directly
if __name__ == "__main__":
    main()