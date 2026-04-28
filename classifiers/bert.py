import os
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)


class SentimentDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts.tolist() if hasattr(texts, "tolist") else list(texts)
        self.labels = labels.tolist() if hasattr(labels, "tolist") else list(labels)
        self.tokenizer = tokenizer

    def __getitem__(self, idx):
        encodings = self.tokenizer(
            self.texts[idx], truncation=True, padding="max_length", max_length=128
        )
        item = {key: torch.tensor(val) for key, val in encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    return {"f1_macro": f1_score(labels, preds, average="macro")}


def train_model(x, y):
    print("\n--- Training BERT ---")

    # 1. Label Encoding
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # 2. (80/20 Split)
    X_train, X_test, y_train, y_test = train_test_split(
        x, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # 3. Setup Tokenizer and Model
    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(le.classes_), ignore_mismatched_sizes=True
    )

    # 4. Package Data for PyTorch
    train_dataset = SentimentDataset(X_train, y_train, tokenizer)
    test_dataset = SentimentDataset(X_test, y_test, tokenizer)

    # 5. Define Training Settings (Replaces GridSearchCV)
    training_args = TrainingArguments(
        output_dir="./bert_checkpoints",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    # 6. Run Training
    trainer.train()

    # 7. Save Winner
    if not os.path.exists("./models/bert"):
        os.makedirs("./models/bert")
    trainer.save_model("./models/bert")
    tokenizer.save_pretrained("./models/bert")

    # 8. Final Evaluation
    print("\n--- FINAL BERT CLASSIFICATION REPORT (Held-Out Test Set) ---")
    predictions = trainer.predict(test_dataset)
    y_pred_encoded = predictions.predictions.argmax(-1)

    y_test_text = le.inverse_transform(y_test)
    y_pred_text = le.inverse_transform(y_pred_encoded)

    print(classification_report(y_test_text, y_pred_text))

    return model
