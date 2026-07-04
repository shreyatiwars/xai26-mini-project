# Explainable Node Classification on the AIFB Knowledge Graph

Post-hoc explainability (SHAP + LIME) for research-group classification on the AIFB RDF
knowledge graph. Given a researcher node, the pipeline predicts which of four AIFB research
groups they belong to, then explains *why* using TreeSHAP and LIME and compares the two
methods quantitatively.

**Course:** Explainable AI (XAI) Mini-Project — Summer Semester 2026
**Institution:** Paderborn University
**Supervisor:** Dr. Stefan Heindorf
**Team:** Srajan Sharma, Shreya Tiwari, Rachana Kundapur Ramesh

---

## Overview

The AIFB dataset is a heterogeneous RDF graph describing a research institute — its people,
publications, projects, research topics, and co-authorship relations. The task is **node
classification**: assign each of 176 researchers to one of four groups.

Instead of a graph neural network, we follow a **RDF-to-tabular** strategy (Strategy 2): the
graph is flattened into a fixed feature matrix (counts + one-hot indicators over 1-, 2-, and
3-hop neighbourhoods), which lets us train classical, more interpretable models and apply
mature post-hoc explainers (SHAP, LIME) directly.

**Target classes**

| Label | Research group | Persons (total) |
|:-----:|-----------------|:---------------:|
| 0 | Business Info & Communication (BusInfoComm) | 73 |
| 1 | Efficient Algorithms (EfficientAlgo) | 28 |
| 2 | Knowledge Management (KnowledgeMgmt) | 60 |
| 3 | Complexity Management (ComplexityMgmt) | 15 |

---

## Pipeline

`main.py` runs the full pipeline end-to-end:

1. **Load** — parse the label TSVs (`completeDataset`, `trainingSet`, `testSet`) into clean
   DataFrames with human-readable labels (`src/load_data.py`).
2. **Analyse** — parse the RDF graph and produce six exploratory plots: class distribution,
   top predicates, node-degree distribution, topics-per-group, publication-types-per-group,
   and a co-authorship heatmap (`src/utils.py`).
3. **Preprocess** — convert the RDF graph into a `176 × 370` tabular feature matrix
   (`src/preprocess.py`).
4. **Train & evaluate** — Random Forest (primary), Decision Tree, and Logistic Regression;
   report train/test accuracy and a per-class classification report (`main.py`).
5. **Explain** — TreeSHAP (global + local) and LIME (local), a side-by-side comparison plot,
   and a top-5 Jaccard agreement score between the two (`src/explain.py`).
6. **Decision-tree rules** — export a human-readable rule set as an interpretable baseline.

---

## Feature engineering

Features are extracted per person from the RDF graph. No feature uses group/affiliation
edges, so there is **no label leakage** (co-authorship features use research *topics*, never
group labels).

- **1-hop:** `rdf:type` (one-hot), publication count, project count, PC-membership count,
  collaborator count
- **2-hop via publication:** publication type (one-hot), publication topic (one-hot)
- **2-hop via project:** project topic (one-hot)
- **3-hop via co-authorship** *(our main contribution)*: topics that a person's co-authors
  publish on (one-hot), number of distinct co-authors, number of distinct topics

Binary columns supported by fewer than `MIN_COL_SUPPORT = 2` persons are pruned. After
pruning, the matrix is `176 rows × 370 features`. Adding the co-author topic features is the
single change that lifts test accuracy from **77.8% → 88.9%**.

> **Reproducibility note.** All `set` / `Counter` iterations in `preprocess.py` are wrapped
> in `sorted()`. Python randomises string hashing per process, so unsorted set iteration
> produced a different feature-column order on every run — which, combined with
> `max_features='sqrt'`, changed the random feature subset sampled at each tree split and
> made accuracies wobble even with `random_state=42`. Sorting makes column order (and hence
> every result) bit-for-bit reproducible across runs.

---

## Results

Final metrics (fixed seeds, deterministic feature order):

| Model | Train accuracy | Test accuracy |
|-------|:--------------:|:-------------:|
| **Random Forest** (`max_depth=4`) | 0.8857 | **0.8889** |
| Decision Tree (`max_depth=5`) | 0.9214 | 0.8611 |
| Logistic Regression | 0.9286 | 0.8889 |

**Random Forest** is the primary model: it matches the best test accuracy while having a
near-zero train–test gap (least overfitting) and is directly compatible with TreeSHAP.

The **88.9% test accuracy is a hard ceiling** for this feature set: four researchers in the
test set have zero publications, so no features can be extracted for them and they cannot be
classified from graph structure. This was confirmed via exhaustive grid search — no
hyperparameter setting exceeds it.

### Explainability findings

- **Global (SHAP):** `CoauthTopic` features — the research topics of a person's co-authors —
  dominate global importance. This matches the decision-tree rules, whose top splits are all
  co-author topics (root split on `id105`, then `id65`, `id13`, `id98`), indicating that
  *who you publish with* is the strongest structural signal for group membership.
- **SHAP vs LIME agreement:** mean top-5 Jaccard similarity ≈ **0.538**. With feature order
  now deterministic and the LIME explainer seeded (`random_state=42`), this value is
  reproducible across runs.

---

## Repository structure

```
xai26-mini-project/
├── main.py                 # pipeline entry point
├── src/
│   ├── load_data.py        # load + label the AIFB TSV files
│   ├── preprocess.py       # RDF graph -> 176x370 feature matrix
│   ├── utils.py            # graph stats + 6 exploratory plots
│   └── explain.py          # SHAP + LIME + comparison + Jaccard
├── aifb-hetero/            # dataset
│   ├── aifbfixed_complete.n3
│   ├── completeDataset.tsv
│   ├── trainingSet.tsv
│   └── testSet.tsv
├── outputs/                # generated plots, CSV, rules (created on run)
│   ├── class_distribution.png
│   ├── top_predicates.png
│   ├── degree_distribution.png
│   ├── topics_per_group.png
│   ├── pub_types_per_group.png
│   ├── coauthor_heatmap.png
│   ├── shap_global_importance.png
│   ├── shap_beeswarm.png
│   ├── shap_local_example.png
│   ├── lime_local_example.png
│   ├── shap_lime_comparison.png
│   ├── model_results.csv
│   └── decision_tree_rules.txt
├── requirements.txt
├── .flake8
└── README.md
```

> The `src/` modules expect the dataset in a sibling `aifb-hetero/` folder
> (`DATA_DIR = ../aifb-hetero` relative to `src/`).

---

## Setup

Requires **Python 3.9+** (recommended for a recent `shap`; also runs on 3.7 via the
version-proof SHAP wrapper in `explain.py`).

```bash
conda create -n xai26-mini python=3.9
conda activate xai26-mini
pip install -r requirements.txt
```

Core dependencies: `scikit-learn`, `shap`, `lime`, `rdflib`, `pandas`, `numpy`, `matplotlib`.

---

## Usage

From the repository root:

```bash
python main.py
```

All artefacts are written to `outputs/` (six EDA plots, five SHAP/LIME plots,
`model_results.csv`, and `decision_tree_rules.txt`).

---

## Report

The written report (Springer LNCS format) is maintained separately in Overleaf. To compile,
the figures from `outputs/` are placed in a `figures/` subfolder referenced by the
`\includegraphics` paths.

---

## Code quality

The repo passes `flake8` with a shared `.flake8` config (`max-line-length = 130`):

```bash
flake8 src/ main.py
```

---

## Notes on reproducibility

- **Model results and SHAP/LIME Jaccard are deterministic** — feature-column order is sorted,
  all estimators use `random_state=42`, and the LIME explainer is seeded. Re-running
  `main.py` reproduces the same numbers bit-for-bit.
