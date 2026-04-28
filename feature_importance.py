import joblib
import pandas as pd
import numpy as np

# ==========================================
# 1. LOGISTIC REGRESSION (Coefficients)
# ==========================================
print("==========================================")
print("       LOGISTIC REGRESSION INSIGHTS       ")
print("==========================================")
lr_model = joblib.load("./models/logistic_regression.pkl")
lr_vect = lr_model.named_steps["tfidf"]
lr_clf = lr_model.named_steps["clf"]
lr_features = lr_vect.get_feature_names_out()

for i, class_label in enumerate(lr_clf.classes_):
    print(f"\n--- Top 10 Keywords driving the '{class_label}' class ---")
    coef_df = pd.DataFrame(
        {"Keyword": lr_features, "Importance Score": lr_clf.coef_[i]}
    )
    top_words = coef_df.sort_values(by="Importance Score", ascending=False).head(10)
    print(top_words.to_string(index=False))

# ==========================================
# 2. NAIVE BAYES (Log Probabilities)
# ==========================================
print("\n\n==========================================")
print("          NAIVE BAYES FEATURE IMPORTANCE          ")
print("==========================================")
nb_model = joblib.load("./models/bayesian_classifier.pkl")

nb_vect = nb_model.named_steps["vect"]
nb_clf = nb_model.named_steps["nb"]
nb_features = nb_vect.get_feature_names_out()

classes = nb_clf.classes_

for i, class_label in enumerate(classes):
    print(f"\n--- Top 10 Keywords DRIVING the '{class_label}' class ---")

    # Get the log probability for the CURRENT class
    current_class_prob = nb_clf.feature_log_prob_[i]

    # Get the average log probability of the OTHER classes
    # This helps us find what makes this class unique
    other_classes_prob = np.delete(nb_clf.feature_log_prob_, i, axis=0)
    avg_other_classes_prob = np.mean(other_classes_prob, axis=0)

    # CALCULATE THE LOG ODDS RATIO
    importance = current_class_prob - avg_other_classes_prob

    # Put it in a DataFrame to sort
    prob_df = pd.DataFrame(
        {"Keyword": nb_features, "Importance (Log Odds)": importance}
    )

    # Sort by highest positive importance
    top_words = prob_df.sort_values(by="Importance (Log Odds)", ascending=False).head(
        10
    )
    print(top_words.to_string(index=False))

# ==========================================
# 3. RANDOM FOREST (Gini Importance)
# ==========================================
print("\n\n==========================================")
print("         RANDOM FOREST INSIGHTS           ")
print("==========================================")
rf_model = joblib.load("./models/random_forest.pkl")
rf_vect = rf_model.named_steps["tfidf"]
rf_clf = rf_model.named_steps["rf"]
rf_features = rf_vect.get_feature_names_out()

print(f"\n--- Top 15 Keywords driving the ENTIRE Random Forest ---")
print("Gini importance")
rf_df = pd.DataFrame(
    {"Keyword": rf_features, "Gini Importance": rf_clf.feature_importances_}
)
top_rf_words = rf_df.sort_values(by="Gini Importance", ascending=False).head(15)
print(top_rf_words.to_string(index=False))
