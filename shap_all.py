import joblib
import shap
import pandas as pd
from transformers import pipeline

sample_texts = [
    "The corporation defaulted on its massive loan and immediately filed for bankruptcy.",  # 12 words
    "Operating profit surged this quarter driven by exceptionally strong retail sales.",  # 11 words
    "The tech firm will announce its standard quarterly earnings report tomorrow.",  # 11 words
    "Shares plummeted sharply after the board announced sudden and massive job cuts.",  # 12 words
]
class_names = ["Negative", "Neutral", "Positive"]
masker = shap.maskers.Text(r"\W")


def print_terminal_shap(model_name, shap_obj, class_index=0):
    print(f"\n{'='*60}")
    print(f" MODEL: {model_name.upper()} ")
    print(f" ANALYZING CLASS: '{class_names[class_index]}' ")
    print(f"{'='*60}")

    for i in range(len(shap_obj)):
        print(f"\n--- Sentence {i+1}: {sample_texts[i]} ---")

        single_sentence_shap = shap_obj[i]

        tokens = single_sentence_shap.data
        scores = single_sentence_shap.values[:, class_index]

        df = pd.DataFrame({"Word": tokens, "SHAP Impact Score": scores})

        df["Absolute Impact"] = df["SHAP Impact Score"].abs()

        df = df[df["Word"].str.strip() != ""]
        top_words = df.sort_values(by="Absolute Impact", ascending=False)

        print(top_words[["Word", "SHAP Impact Score"]].to_string(index=False))


# RUNNING THE EXPERIMENTS
print("Loading models and calculating SHAP... (Please wait)")

# 1. Naive Bayes
nb_model = joblib.load("./models/bayesian_classifier.pkl")
nb_explainer = shap.Explainer(nb_model.predict_proba, masker, output_names=class_names)
nb_shap_values = nb_explainer(sample_texts)
print_terminal_shap("Naive Bayes", nb_shap_values)

# 2. Logistic Regression
lr_model = joblib.load("./models/logistic_regression.pkl")
lr_explainer = shap.Explainer(lr_model.predict_proba, masker, output_names=class_names)
lr_shap_values = lr_explainer(sample_texts)
print_terminal_shap("Logistic Regression", lr_shap_values)

# 3. Random Forest
rf_model = joblib.load("./models/random_forest.pkl")
rf_explainer = shap.Explainer(rf_model.predict_proba, masker, output_names=class_names)
rf_shap_values = rf_explainer(sample_texts)
print_terminal_shap("Random Forest", rf_shap_values)

# 4. BERT
bert_pipe = pipeline(
    "text-classification", model="./models/bert", tokenizer="./models/bert", top_k=None
)
bert_explainer = shap.Explainer(bert_pipe)
bert_shap_values = bert_explainer(sample_texts)
print_terminal_shap("BERT Neural Network", bert_shap_values)
