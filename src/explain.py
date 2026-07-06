"""
explain.py
----------
Generates and compares SHAP and LIME explanations for the Random Forest.

Outputs:
  shap_global_importance.png  - mean |SHAP| per class (global)
  shap_beeswarm.png           - SHAP dot plot for dominant class
  shap_local_example.png      - SHAP local explanation for one person
  lime_local_example.png      - LIME local explanation for same person
  shap_lime_comparison.png    - side-by-side SHAP vs LIME
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer

# Larger, readable fonts for all plots (fixes tiny-text figures in the report)
plt.rcParams.update({
    "font.size":        14,
    "axes.titlesize":   16,
    "axes.labelsize":   14,
    "xtick.labelsize":  12,
    "ytick.labelsize":  12,
    "figure.titlesize": 18,
    "savefig.dpi":      200,
})

SHORT_LABEL = {
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id1instance": "BusInfoComm",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id2instance": "EfficientAlgo",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id3instance": "KnowledgeMgmt",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id4instance": "ComplexityMgmt",
}


def _readable(feature_names):
    out = []
    for f in feature_names:
        if   f == "pub_count":             out.append("# Publications")
        elif f == "project_count":         out.append("# Projects")
        elif f == "memberOfPC_count":      out.append("# PC Memberships")
        elif f == "cooperateWith_count":   out.append("# Collaborators")
        elif f.startswith("type__"):       out.append("Type: "      + f.split("__")[1])
        elif f.startswith("pub_type__"):   out.append("PubType: "   + f.split("__")[1])
        elif f.startswith("pub_topic__"):  out.append("Topic: "     + f.split("__")[1][:28])
        elif f.startswith("proj_topic__"): out.append("ProjTopic: " + f.split("__")[1][:23])
        elif f.startswith("coauth_topic__"): out.append("CoauthTopic: " + f.split("__")[1][:20])
        elif f == "n_distinct_coauthors": out.append("# Co-authors")
        elif f == "n_distinct_topics":    out.append("# Topics")
        else:                              out.append(f[:38])
    return out


# ── SHAP ──────────────────────────────────────────────────────────────────────

def compute_shap(rf_model, X_test):
    explainer  = shap.TreeExplainer(rf_model)
    shap_arr   = np.array(explainer.shap_values(X_test.values.astype(float)))
    # shape: (n_samples, n_features, n_classes)
    return shap_arr, explainer


def plot_shap_global(shap_arr, readable_names, class_names, output_dir):
    n_classes = len(class_names)
    # 2x2 grid (instead of 1x4) gives each panel much more room; independent
    # y-axes so every panel shows its OWN top features with readable labels.
    ncols = 2
    nrows = int(np.ceil(n_classes / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 5.5 * nrows))
    axes = np.array(axes).reshape(-1)

    for cls_idx in range(n_classes):
        ax = axes[cls_idx]
        mean_abs = np.abs(shap_arr[:, :, cls_idx]).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[-10:]          # top 10 (was 15) -> less cramped
        ax.barh([readable_names[i] for i in top_idx], mean_abs[top_idx],
                color="#4C72B0")
        ax.set_title(f"Class: {class_names[cls_idx]}", fontsize=16, pad=8)
        ax.set_xlabel("Mean |SHAP value|")
        ax.tick_params(axis="y", labelsize=11)

    # hide any unused panels
    for j in range(n_classes, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("SHAP — Global Feature Importance per Research Group",
                 fontsize=18, y=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    path = os.path.join(output_dir, "shap_global_importance.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {path}")


def plot_shap_beeswarm(shap_arr, X_test, readable_names, class_names,
                       dominant_cls, output_dir):
    plt.figure(figsize=(12, 9))
    shap.summary_plot(shap_arr[:, :, dominant_cls],
                      X_test.values.astype(float),
                      feature_names=readable_names,
                      max_display=12, show=False, plot_type="dot")
    plt.title(f"SHAP Beeswarm — Class: {class_names[dominant_cls]}", fontsize=16)
    plt.xlabel("SHAP value (impact on model output)", fontsize=14)
    plt.tight_layout()
    path = os.path.join(output_dir, "shap_beeswarm.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {path}")


def plot_shap_local(shap_arr, sample_idx, readable_names, class_names,
                    dominant_cls, person_id, output_dir):
    sv      = shap_arr[sample_idx, :, dominant_cls]
    top_idx = np.argsort(np.abs(sv))[-10:]
    top_feats, top_sv = [readable_names[i] for i in top_idx], sv[top_idx]
    colors  = ["#d73027" if v > 0 else "#4575b4" for v in top_sv]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(top_feats, top_sv, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value  (red = supports class, blue = against)")
    ax.set_title(f"SHAP Local Explanation — {person_id}\n"
                 f"Predicted: {class_names[dominant_cls]}", fontsize=15)
    plt.tight_layout()
    path = os.path.join(output_dir, "shap_local_example.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {path}")
    return top_feats, top_sv


# ── LIME ──────────────────────────────────────────────────────────────────────

def compute_lime_local(rf_model, X_train, X_test, sample_idx,
                       readable_names, dominant_cls, n_features=10):
    explainer = LimeTabularExplainer(
        training_data=X_train.values.astype(float),
        feature_names=readable_names,
        class_names=list(range(rf_model.n_classes_)),
        mode="classification",
        random_state=42,
    )
    exp = explainer.explain_instance(
        X_test.values[sample_idx].astype(float),
        rf_model.predict_proba,
        num_features=n_features,
        labels=[dominant_cls],
    )
    return exp.as_list(label=dominant_cls)


def plot_lime_local(lime_weights, class_names, dominant_cls, person_id, output_dir):
    labels = [w[0][:45] for w in lime_weights]
    values = [w[1]      for w in lime_weights]
    colors = ["#d73027" if v > 0 else "#4575b4" for v in values]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("LIME weight  (red = supports class, blue = against)")
    ax.set_title(f"LIME Local Explanation — {person_id}\n"
                 f"Predicted: {class_names[dominant_cls]}", fontsize=15)
    plt.tight_layout()
    path = os.path.join(output_dir, "lime_local_example.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {path}")


# ── SHAP vs LIME comparison ───────────────────────────────────────────────────

def plot_shap_lime_comparison(shap_top_feats, shap_top_sv, lime_weights,
                               class_names, dominant_cls, person_id, output_dir):
    def normalise(vals):
        mx = max(abs(v) for v in vals) if vals else 1
        return [v / mx for v in vals]

    shap_feats  = [f[:35] for f in shap_top_feats]
    shap_norm   = normalise(list(shap_top_sv))
    lime_feats  = [w[0][:35] for w in lime_weights[:10]]
    lime_norm   = normalise([w[1] for w in lime_weights[:10]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))

    ax1.barh(shap_feats, shap_norm,
             color=["#d73027" if v > 0 else "#4575b4" for v in shap_norm])
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_title("SHAP (normalised)", fontsize=16)
    ax1.set_xlabel("Normalised SHAP value")
    ax1.tick_params(axis="y", labelsize=12)

    ax2.barh(lime_feats, lime_norm,
             color=["#d73027" if v > 0 else "#4575b4" for v in lime_norm])
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_title("LIME (normalised)", fontsize=16)
    ax2.set_xlabel("Normalised LIME weight")
    ax2.tick_params(axis="y", labelsize=12)

    fig.suptitle(
        f"SHAP vs LIME — {person_id}  |  Class: {class_names[dominant_cls]}",
        fontsize=18)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(output_dir, "shap_lime_comparison.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {path}")


def compute_top_k_agreement(shap_arr, rf_model, X_train, X_test,
                             readable_names, y_test, k=5):
    lime_explainer = LimeTabularExplainer(
        training_data=X_train.values.astype(float),
        feature_names=readable_names,
        class_names=list(range(rf_model.n_classes_)),
        mode="classification",
        random_state=42,
    )
    jaccard_scores = []
    print(f"Computing top-{k} Jaccard agreement (SHAP vs LIME) ...")
    for i, cls in enumerate(list(y_test)):
        cls = int(cls)
        shap_top = set(np.argsort(np.abs(shap_arr[i, :, cls]))[-k:])
        try:
            exp      = lime_explainer.explain_instance(
                X_test.values[i].astype(float), rf_model.predict_proba,
                num_features=k, labels=[cls])
            lime_top = set()
            for feat_str, _ in exp.as_list(label=cls):
                for idx, name in enumerate(readable_names):
                    if name[:20] in feat_str or feat_str[:20] in name:
                        lime_top.add(idx)
                        break
        except Exception:
            continue
        if lime_top:
            jaccard_scores.append(len(shap_top & lime_top) / len(shap_top | lime_top))

    mean_j = np.mean(jaccard_scores) if jaccard_scores else 0.0
    print(f"  Mean top-{k} Jaccard (SHAP vs LIME): {mean_j:.3f}  "
          f"(1.0 = perfect agreement)")
    return mean_j, jaccard_scores


# ── Main entry point ──────────────────────────────────────────────────────────

def run_explanations(rf_model, X_train, X_test, y_test, int_to_label,
                     output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)

    readable_names = _readable(list(X_train.columns))
    class_names    = [SHORT_LABEL.get(int_to_label[i], str(i))
                      for i in sorted(int_to_label.keys())]
    dominant_cls   = int(pd.Series(list(y_test)).value_counts().idxmax())
    sample_idx     = next((i for i, y in enumerate(list(y_test))
                           if y == dominant_cls), 0)
    person_id      = X_test.index[sample_idx].split("/")[-1]

    print(f"\n  Person: {person_id}  |  Class: {class_names[dominant_cls]}")

    # SHAP
    print("  Computing SHAP ...")
    shap_arr, _ = compute_shap(rf_model, X_test)
    plot_shap_global(shap_arr, readable_names, class_names, output_dir)
    plot_shap_beeswarm(shap_arr, X_test, readable_names, class_names,
                       dominant_cls, output_dir)
    shap_top_feats, shap_top_sv = plot_shap_local(
        shap_arr, sample_idx, readable_names, class_names,
        dominant_cls, person_id, output_dir)

    # LIME
    print("  Computing LIME ...")
    lime_weights = compute_lime_local(rf_model, X_train, X_test,
                                      sample_idx, readable_names, dominant_cls)
    plot_lime_local(lime_weights, class_names, dominant_cls, person_id, output_dir)

    # Comparison
    plot_shap_lime_comparison(shap_top_feats, shap_top_sv, lime_weights,
                               class_names, dominant_cls, person_id, output_dir)

    # Quantitative agreement
    mean_jaccard, _ = compute_top_k_agreement(
        shap_arr, rf_model, X_train, X_test, readable_names, y_test, k=5)

    return shap_arr, lime_weights, mean_jaccard
