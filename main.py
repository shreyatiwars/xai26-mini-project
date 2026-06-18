"""
main.py
-------
XAI Mini Project — AIFB Dataset (Strategy 2)
Paderborn University, Summer 2026

Pipeline:
  1. Load data
  2. Data analysis  (6 plots)
  3. Preprocess: RDF -> tabular (219 features)
  4. Train: Random Forest, Decision Tree, Logistic Regression
  5. Evaluate on train/test
  6. Explain: SHAP + LIME, comparison plot, Jaccard agreement
  7. Decision tree rules (interpretable baseline)
"""

import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from load_data import load_rdf_data
from utils import load_graph, run_full_analysis
from preprocess import preprocess
from explain import run_explanations

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SHORT_LABEL = {
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id1instance": "BusInfoComm",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id2instance": "EfficientAlgo",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id3instance": "KnowledgeMgmt",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id4instance": "ComplexityMgmt",
}


def run_model_training(X_train, X_test, y_train, y_test, int_to_label):
    print("\n" + "=" * 55)
    print("STEP 3 — MODEL TRAINING & EVALUATION")
    print("=" * 55)

    models = {
        "Random Forest":      RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42, n_jobs=-1),
        "Decision Tree":      DecisionTreeClassifier(max_depth=5, random_state=42),
        "Logistic Regression":LogisticRegression(max_iter=1000, random_state=42, C=1.0),
    }

    results = {}
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        tr = accuracy_score(y_train, model.predict(X_train))
        te = accuracy_score(y_test,  model.predict(X_test))
        results[name] = {"Train Accuracy": tr, "Test Accuracy": te}
        trained[name] = model
        print(f"  {name:<25}  Train: {tr:.4f}  |  Test: {te:.4f}")

    class_names = [SHORT_LABEL.get(int_to_label[i], str(i))
                   for i in sorted(int_to_label.keys())]
    print(f"\nDetailed report — Random Forest (test set):")
    print(classification_report(y_test, trained["Random Forest"].predict(X_test),
                                 target_names=class_names))

    pd.DataFrame(results).T.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"))
    print(f"Saved model results -> {OUTPUT_DIR}/model_results.csv")
    return trained, results


def print_dt_rules(dt, X_train, int_to_label):
    print("\n" + "=" * 55)
    print("STEP 6 — DECISION TREE RULES (depth 3 preview)")
    print("=" * 55)
    from explain import _readable
    readable = _readable(list(X_train.columns))
    class_names = [SHORT_LABEL.get(int_to_label[i], str(i))
                   for i in sorted(int_to_label.keys())]
    rules = export_text(dt, feature_names=readable,
                        class_names=class_names, max_depth=3)
    print(rules[:2500])
    with open(os.path.join(OUTPUT_DIR, "decision_tree_rules.txt"), "w") as f:
        f.write(rules)
    print(f"Full rules -> {OUTPUT_DIR}/decision_tree_rules.txt")


if __name__ == "__main__":
    # 1. Load
    complete_df, train_df, test_df = load_rdf_data()

    # 2. Data analysis (6 plots)
    print("\n" + "=" * 55)
    print("STEP 1 — DATA ANALYSIS")
    print("=" * 55)
    g = load_graph()
    run_full_analysis(g, complete_df, output_dir=OUTPUT_DIR)

    # 3. Preprocess
    print("\n" + "=" * 55)
    print("STEP 2 — PREPROCESSING (RDF -> Tabular)")
    print("=" * 55)
    X_train, X_test, y_train, y_test, feature_df, label_to_int, int_to_label = \
        preprocess(g, complete_df, train_df, test_df)

    # 4 & 5. Train + Evaluate
    trained, results = run_model_training(X_train, X_test, y_train, y_test, int_to_label)

    # 6. SHAP + LIME explanations
    print("\n" + "=" * 55)
    print("STEP 4 — EXPLANATIONS (SHAP + LIME)")
    print("=" * 55)
    shap_arr, lime_weights, mean_jaccard = run_explanations(
        trained["Random Forest"], X_train, X_test, y_test,
        int_to_label, output_dir=OUTPUT_DIR)

    # 7. Decision tree rules
    print_dt_rules(trained["Decision Tree"], X_train, int_to_label)

    print("\n" + "=" * 55)
    print("SUMMARY")
    print("=" * 55)
    print(f"  Best model (RF) test accuracy : {results['Random Forest']['Test Accuracy']:.4f}")
    print(f"  SHAP vs LIME top-5 Jaccard    : {mean_jaccard:.3f}")
    print(f"  All outputs saved to          : {OUTPUT_DIR}/")
    print("=" * 55)
