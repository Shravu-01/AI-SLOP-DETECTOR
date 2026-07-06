"""
detector.py — uses a pre-trained AI-text detection model from Hugging Face.
Model: fakespot-ai/roberta-base-ai-text-detection-v1
"""
from transformers import pipeline

# Load the ready-made model (downloads once, then cached)
classifier = pipeline(
    "text-classification",
    model="fakespot-ai/roberta-base-ai-text-detection-v1",
)

def detect_with_model(text: str):
    result = classifier(text[:2000])[0]  # limit length for speed
    label_raw = result["label"].lower()
    score = result["score"]

    # This model outputs labels like "ai"/"human" or "LABEL_1"/"LABEL_0"
    is_ai = ("ai" in label_raw) or (label_raw == "label_1")

    label = "AI-Generated (Slop)" if is_ai else "Human-Written"
    ai_prob = score if is_ai else (1 - score)

    return {
        "label": label,
        "ai_probability": round(ai_prob * 100, 2),
        "human_probability": round((1 - ai_prob) * 100, 2),
        "confidence": round(score * 100, 2),
    }


# Quick test — runs only when you do "python detector.py"
if __name__ == "__main__":
    sample = "The mitochondria is the powerhouse of the cell and plays a vital role."
    print(detect_with_model(sample))