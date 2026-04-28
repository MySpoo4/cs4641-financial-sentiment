import pandas as pd
import numpy as np
import shap
from collections import defaultdict
from transformers import pipeline

# IMPORTANT: Import your dataset module here
from dataset import x, y


print("\n\n==========================================")
print("           BERT GLOBAL SHAP INSIGHTS      ")
print("==========================================")

# 1. Take a sample of 150 sentences
x_list = x.tolist() if hasattr(x, "tolist") else list(x)
np.random.seed(42)  # For reproducible results
sample_texts = np.random.choice(x_list, size=150, replace=False).tolist()

print(f"Loading BERT and calculating SHAP values on {len(sample_texts)} samples...")
print("(This may take a few minutes. Grab a coffee!)")

# 2. Setup the HuggingFace Pipeline and SHAP Explainer
bert_pipe = pipeline(
    "text-classification", model="./models/bert", tokenizer="./models/bert", top_k=None
)
masker = shap.maskers.Text(r"\W")
bert_explainer = shap.Explainer(bert_pipe, masker)
bert_shap_values = bert_explainer(sample_texts)

# 3. Calculate Global Impact per Class
bert_class_names = ["Negative", "Neutral", "Positive"]

for class_index, class_label in enumerate(bert_class_names):
    print(f"\n--- Top 10 Keywords DRIVING the '{class_label}' class (BERT) ---")

    global_scores = defaultdict(list)

    for i in range(len(sample_texts)):
        sentence_shap = bert_shap_values[i]

        tokens = sentence_shap.data
        scores = np.array(sentence_shap.values)[:, class_index]

        for token, score in zip(tokens, scores):
            clean_token = token.strip().lower()
            if clean_token != "":
                global_scores[clean_token].append(abs(score))

    mean_scores = {word: np.mean(impacts) for word, impacts in global_scores.items()}

    df_global = pd.DataFrame(
        list(mean_scores.items()), columns=["Keyword", "Mean Abs SHAP Impact"]
    )
    top_global = df_global.sort_values(by="Mean Abs SHAP Impact", ascending=False).head(
        10
    )

    print(top_global.to_string(index=False))
