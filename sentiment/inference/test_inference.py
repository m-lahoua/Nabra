from .predict import SentimentClassifier


# Load the trained sentiment classifier
classifier = SentimentClassifier()

# Display the device used for inference
print("Device:", classifier.device)

# Define test sentences in Moroccan Darija
samples = [
    "هاد المنتوج زوين بزاف",
    "الخدمة ماشي مزيانة",
    "الثمن هو 200 درهم",
    "عجباتني الخدمة ديالكم",
    "ما عجبني والو فهاد المطعم",
    "غدا غادي نمشي للرباط",
    "معجبنيش المطعم",
    "الماكلة خايبة بزاف",
    "الماكلة خايبة"
]

# Generate predictions for each sentence
for text in samples:
    result = classifier.predict(text)

    # Display the input and predicted sentiment
    print(f"\nText: {text}")
    print(f"Sentiment: {result['sentiment']}")
    print(f"Confidence: {result['confidence']:.2%}")

    # Display probabilities for all sentiment classes
    for label, probability in result["probabilities"].items():
        print(f"  {label}: {probability:.2%}")