"""
utils.py
--------
Dataset analysis utilities for the AIFB knowledge graph.

Plots produced:
  1. class_distribution.png    - bar chart of research group sizes
  2. top_predicates.png        - top 12 edge types by frequency
  3. degree_distribution.png   - histogram of node out-degrees
  4. topics_per_group.png      - heatmap: research topics per group
  5. pub_types_per_group.png   - stacked bar: publication types per group
  6. coauthor_heatmap.png      - co-authorship connections between groups
"""

import os as _os
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from rdflib import Graph, URIRef

DATA_DIR = _os.path.join(_os.path.dirname(__file__), "..", "aifb-hetero")
RDF_FILE = _os.path.join(DATA_DIR, "aifbfixed_complete.n3")

SWRC         = "http://swrc.ontoware.org/ontology#"
PRED_TYPE    = URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
PRED_PUBLICATION = URIRef(SWRC + "publication")
PRED_IS_ABOUT    = URIRef(SWRC + "isAbout")

SHORT_GROUP = {
    "id1instance": "BusInfoComm",
    "id2instance": "EfficientAlgo",
    "id3instance": "KnowledgeMgmt",
    "id4instance": "ComplexityMgmt",
}


def load_graph():
    g = Graph()
    g.parse(RDF_FILE, format="n3")
    return g


def compute_graph_statistics(g):
    subjects   = set()
    predicates = Counter()
    objects    = set()
    node_types = Counter()

    for s, p, o in g:
        subjects.add(str(s))
        predicates[str(p).split("#")[-1].split("/")[-1]] += 1
        objects.add(str(o))
        if str(p).endswith("#type") or str(p).endswith("/type"):
            node_types[str(o).split("#")[-1].split("/")[-1]] += 1

    return {
        "total_triples":     len(g),
        "unique_subjects":   len(subjects),
        "unique_predicates": len(predicates),
        "unique_objects":    len(objects),
        "top_predicates":    predicates.most_common(15),
        "top_node_types":    node_types.most_common(10),
    }


def print_statistics(stats):
    print("=" * 55)
    print("AIFB DATASET — GRAPH STATISTICS")
    print("=" * 55)
    print(f"  Total triples      : {stats['total_triples']:,}")
    print(f"  Unique subjects    : {stats['unique_subjects']:,}")
    print(f"  Unique predicates  : {stats['unique_predicates']:,}")
    print(f"  Unique objects     : {stats['unique_objects']:,}")
    print("\n  Top 15 Predicates:")
    for pred, cnt in stats["top_predicates"]:
        print(f"    {pred:<35} {cnt:,}")
    print("\n  Top 10 Node Types:")
    for ntype, cnt in stats["top_node_types"]:
        print(f"    {ntype:<35} {cnt:,}")
    print("=" * 55)


def plot_class_distribution(complete_df, save_path="class_distribution.png"):
    counts = complete_df["label_name"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(counts.index, counts.values, color="#4C72B0")
    ax.set_xlabel("Number of Persons")
    ax.set_title("AIFB — Research Group Distribution")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=10)
    ax.set_xlim(0, counts.max() + 12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved -> {save_path}")


def plot_top_predicates(stats, save_path="top_predicates.png"):
    preds, counts = zip(*stats["top_predicates"][:12])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(list(reversed(preds)), list(reversed(counts)), color="#55A868")
    ax.set_xlabel("Number of Triples")
    ax.set_title("AIFB — Top 12 Predicate (Edge) Types")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved -> {save_path}")


def plot_degree_distribution(g, save_path="degree_distribution.png"):
    degree = Counter(str(s) for s, p, o in g)
    deg_values = list(degree.values())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, yscale, title in zip(axes,
                                  ["linear", "log"],
                                  ["Degree Distribution (linear)",
                                   "Degree Distribution (log scale)"]):
        ax.hist(deg_values, bins=50, color="#4C72B0", edgecolor="white")
        if yscale == "log":
            ax.set_yscale("log")
        ax.set_xlabel("Out-degree")
        ax.set_ylabel("Number of nodes")
        ax.set_title(title)
        ax.axvline(np.mean(deg_values), color="black", linestyle="--",
                   linewidth=1, label=f"Mean: {np.mean(deg_values):.1f}")
        ax.axvline(np.median(deg_values), color="orange", linestyle="--",
                   linewidth=1, label=f"Median: {np.median(deg_values):.1f}")
        ax.legend(fontsize=8)

    plt.suptitle("AIFB — Node Degree Distribution", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved -> {save_path}")
    print(f"  Degree: min={min(deg_values)}, max={max(deg_values)}, "
          f"mean={np.mean(deg_values):.1f}, median={np.median(deg_values):.1f}")


def plot_topics_per_group(g, complete_df, save_path="topics_per_group.png"):
    person_to_group = {
        row["person"]: SHORT_GROUP.get(row["label_affiliation"].split("/")[-1], "Other")
        for _, row in complete_df.iterrows()
    }
    group_topics = defaultdict(Counter)
    for person_uri, group in person_to_group.items():
        node = URIRef(person_uri)
        for _, _, pub in g.triples((node, PRED_PUBLICATION, None)):
            for _, _, topic in g.triples((pub, PRED_IS_ABOUT, None)):
                group_topics[group][str(topic).split("/")[-1]] += 1

    all_topics = Counter()
    for c in group_topics.values():
        all_topics.update(c)
    top_topics = [t for t, _ in all_topics.most_common(20)]

    groups = list(SHORT_GROUP.values())
    matrix = np.array([[group_topics[g].get(t, 0) for t in top_topics] for g in groups], dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    matrix /= row_sums

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(top_topics)))
    ax.set_xticklabels(top_topics, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups, fontsize=9)
    ax.set_title("Research Topic Coverage per Group (normalised)")
    plt.colorbar(im, ax=ax, label="Relative frequency")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved -> {save_path}")


def plot_pub_types_per_group(g, complete_df, save_path="pub_types_per_group.png"):
    person_to_group = {
        row["person"]: SHORT_GROUP.get(row["label_affiliation"].split("/")[-1], "Other")
        for _, row in complete_df.iterrows()
    }
    PUB_TYPES = ["Article", "InProceedings", "TechnicalReport",
                 "InCollection", "Book", "Proceedings", "Other"]
    group_pub_types = defaultdict(Counter)
    for person_uri, group in person_to_group.items():
        node = URIRef(person_uri)
        for _, _, pub in g.triples((node, PRED_PUBLICATION, None)):
            pub_type = "Other"
            for _, _, t in g.triples((pub, PRED_TYPE, None)):
                t_short = str(t).split("#")[-1].split("/")[-1]
                if t_short in PUB_TYPES:
                    pub_type = t_short
                    break
            group_pub_types[group][pub_type] += 1

    groups = list(SHORT_GROUP.values())
    df_plot = pd.DataFrame(
        {pt: [group_pub_types[g].get(pt, 0) for g in groups] for pt in PUB_TYPES},
        index=groups)
    df_pct = df_plot.div(df_plot.sum(axis=1), axis=0) * 100
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD", "#AAAAAA"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(groups))
    for i, pt in enumerate(PUB_TYPES):
        ax.bar(groups, df_pct[pt].values, bottom=bottom, label=pt, color=colors[i])
        bottom += df_pct[pt].values
    ax.set_ylabel("Percentage of publications (%)")
    ax.set_title("Publication Types per Research Group")
    ax.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1.18, 1))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {save_path}")


def plot_coauthor_heatmap(g, complete_df, save_path="coauthor_heatmap.png"):
    person_to_group = {
        row["person"]: SHORT_GROUP.get(row["label_affiliation"].split("/")[-1], "Other")
        for _, row in complete_df.iterrows()
    }
    pub_to_authors = defaultdict(set)
    for person_uri in person_to_group:
        node = URIRef(person_uri)
        for _, _, pub in g.triples((node, PRED_PUBLICATION, None)):
            pub_to_authors[str(pub)].add(person_uri)

    groups = list(SHORT_GROUP.values())
    group_idx = {g: i for i, g in enumerate(groups)}
    matrix = np.zeros((len(groups), len(groups)))
    for pub, authors in pub_to_authors.items():
        grps = list(set(person_to_group[a] for a in authors if a in person_to_group))
        for gi in grps:
            for gj in grps:
                matrix[group_idx[gi], group_idx[gj]] += 1

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups, fontsize=9)
    ax.set_title("Co-authorship Matrix between Research Groups")
    plt.colorbar(im, ax=ax, label="# shared publications")
    for i in range(len(groups)):
        for j in range(len(groups)):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if matrix[i, j] > matrix.max() * 0.5 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved -> {save_path}")


def run_full_analysis(g, complete_df, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    stats = compute_graph_statistics(g)
    print_statistics(stats)
    plot_class_distribution(complete_df,  f"{output_dir}/class_distribution.png")
    plot_top_predicates(stats,             f"{output_dir}/top_predicates.png")
    plot_degree_distribution(g,            f"{output_dir}/degree_distribution.png")
    plot_topics_per_group(g, complete_df,  f"{output_dir}/topics_per_group.png")
    plot_pub_types_per_group(g, complete_df, f"{output_dir}/pub_types_per_group.png")
    plot_coauthor_heatmap(g, complete_df,  f"{output_dir}/coauthor_heatmap.png")
    return stats
