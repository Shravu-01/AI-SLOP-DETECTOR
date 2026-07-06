"""
train_model.py
Fine-tunes DistilBERT to classify text as AI-generated (slop) or human.
Adapted for the 'gouwsxander/wikipedia-human-ai' dataset which has
columns: page_title, human_text, ai_text
Run once: python train_model.py
"""
import os
import numpy as np
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from dotenv import load_dotenv

load_dotenv()

# ---- CONFIG ----
MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = os.getenv("HF_DATASET_NAME", "gouwsxander/wikipedia-human-ai")
OUTPUT_DIR = "saved_model"


def build_labeled_dataset():
    """
    Loads the paired dataset and reshapes it:
    each row (human_text, ai_text) -> two rows with labels (0=human, 1=ai).
    """
    print(f"Loading dataset: {DATASET_NAME}")
    raw = load_dataset(DATASET_NAME, split="train")
    print("Original columns:", raw.column_names)  # ['page_title', 'human_text', 'ai_text']

    texts = []
    labels = []
    for row in raw:
        # Human example
        if row["human_text"]:
            texts.append(row["human_text"])
            labels.append(0)  # 0 = human
        # AI example
        if row["ai_text"]:
            texts.append(row["ai_text"])
            labels.append(1)  # 1 = AI (slop)

    print(f"Total labeled examples after reshaping: {len(texts)}")

    # Build a fresh dataset and split 80/20 into train/test
    ds = Dataset.from_dict({"text": texts, "label": labels})
    ds = ds.train_test_split(test_size=0.2, seed=42)
    return ds


def main():
    dataset = build_labeled_dataset()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=512)

    tokenized = dataset.map(tokenize_fn, batched=True)
    tokenized = tokenized.rename_column("label", "labels")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary"
        )
        acc = accuracy_score(labels, preds)
        return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

    args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ Model saved to '{OUTPUT_DIR}'")


if __name__ == "__main__":
    main()