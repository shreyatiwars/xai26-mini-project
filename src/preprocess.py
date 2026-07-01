"""
preprocess.py
-------------
Converts the AIFB RDF graph into a tabular DataFrame for classical ML.

Features extracted per person (all one-hot or simple counts):
  - 1-hop: rdf:type (one-hot), publication count, project count,
           PC membership count, collaborator count
  - 2-hop via publication: publication type (one-hot), publication topic (one-hot)
  - 2-hop via project:     project topic (one-hot)
  - 3-hop via co-authorship: co-authors' publication topics (one-hot),
           number of distinct co-authors, number of distinct topics
    (NOTE: co-author features use TOPICS only, never group labels,
     so there is no label leakage.)

Binary columns appearing in fewer than MIN_COL_SUPPORT persons are dropped.
"""

import os as _os
import pandas as pd
from rdflib import URIRef
from collections import defaultdict, Counter

DATA_DIR = _os.path.join(_os.path.dirname(__file__), "..", "aifb-hetero")
RDF_FILE = _os.path.join(DATA_DIR, "aifbfixed_complete.n3")

MIN_COL_SUPPORT = 2          # lowered from 3 -> keeps more informative topic columns

SWRC             = "http://swrc.ontoware.org/ontology#"
PRED_TYPE        = URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
PRED_AFFIL       = URIRef(SWRC + "affiliation")
PRED_PUBLICATION = URIRef(SWRC + "publication")
PRED_WORKS_AT    = URIRef(SWRC + "worksAtProject")
PRED_IS_ABOUT    = URIRef(SWRC + "isAbout")
PRED_MEMBER_PC   = URIRef(SWRC + "memberOfPC")
PRED_COOPERATE   = URIRef(SWRC + "cooperateWith")
PRED_AUTHOR      = URIRef(SWRC + "author")


def _short(uri):
    return uri.split("#")[-1].split("/")[-1]


def build_feature_matrix(g, person_uris):
    # Precompute: which persons authored each publication (for co-author lookup)
    pub_authors = defaultdict(set)
    for s, _, o in g.triples((None, PRED_AUTHOR, None)):
        pub_authors[str(s)].add(str(o))

    rows = defaultdict(dict)
    for p_uri in person_uris:
        node = URIRef(p_uri)
        row  = {}

        # 1-hop: rdf:type
        for _, _, o in g.triples((node, PRED_TYPE, None)):
            row[f"type__{_short(str(o))}"] = 1

        # 1-hop: publication count + 2-hop features
        pub_nodes = [o for _, _, o in g.triples((node, PRED_PUBLICATION, None))]
        row["pub_count"] = len(pub_nodes)

        coauthors = set()
        for pub in pub_nodes:
            for _, _, o in g.triples((pub, PRED_TYPE, None)):
                row[f"pub_type__{_short(str(o))}"] = 1
            for _, _, o in g.triples((pub, PRED_IS_ABOUT, None)):
                row[f"pub_topic__{_short(str(o))}"] = 1
            # collect co-authors of this publication
            for coauth in pub_authors.get(str(pub), set()):
                if coauth != p_uri:
                    coauthors.add(coauth)

        # 3-hop: topics that this person's co-authors publish on (one-hot)
        coauthor_topics = Counter()
        for coauth in sorted(coauthors):
            cnode = URIRef(coauth)
            for _, _, cpub in g.triples((cnode, PRED_PUBLICATION, None)):
                for _, _, t in g.triples((cpub, PRED_IS_ABOUT, None)):
                    coauthor_topics[_short(str(t))] += 1
        for t in sorted(coauthor_topics):
            row[f"coauth_topic__{t}"] = 1

        row["n_distinct_coauthors"] = len(coauthors)

        # 1-hop: project count + 2-hop features
        proj_nodes = [o for _, _, o in g.triples((node, PRED_WORKS_AT, None))]
        row["project_count"] = len(proj_nodes)
        for proj in proj_nodes:
            for _, _, o in g.triples((proj, PRED_IS_ABOUT, None)):
                row[f"proj_topic__{_short(str(o))}"] = 1

        # 1-hop: PC memberships and collaborators
        row["memberOfPC_count"]    = sum(1 for _ in g.triples((node, PRED_MEMBER_PC,  None)))
        row["cooperateWith_count"] = sum(1 for _ in g.triples((node, PRED_COOPERATE,  None)))

        # aggregate: distinct topic count
        row["n_distinct_topics"] = sum(1 for k in row if k.startswith("pub_topic__"))

        rows[p_uri] = row

    df = pd.DataFrame.from_dict(rows, orient="index").fillna(0)
    df.index.name = "person"

    # Drop rare binary columns (count columns are always kept)
    numeric_cols = {"pub_count", "project_count", "memberOfPC_count",
                    "cooperateWith_count", "n_distinct_coauthors", "n_distinct_topics"}
    binary_cols  = [c for c in df.columns if c not in numeric_cols]
    rare         = df[binary_cols].sum(axis=0)
    rare         = rare[rare < MIN_COL_SUPPORT].index.tolist()
    df           = df.drop(columns=rare)

    print(f"Feature matrix shape after pruning rare cols: {df.shape}")
    return df


def get_labels(complete_df):
    label_uris    = complete_df.set_index("person")["label_affiliation"]
    unique_labels = sorted(label_uris.unique())
    label_to_int  = {lbl: i for i, lbl in enumerate(unique_labels)}
    int_to_label  = {v: k for k, v in label_to_int.items()}
    return label_uris.map(label_to_int), label_to_int, int_to_label


def preprocess(g, complete_df, train_df, test_df):
    print("Building feature matrix from RDF graph ...")
    feature_df = build_feature_matrix(g, complete_df["person"].tolist())

    y_all, label_to_int, int_to_label = get_labels(complete_df)
    y_all = y_all.reindex(feature_df.index)

    train_mask = feature_df.index.isin(set(train_df["person"].tolist()))
    test_mask  = feature_df.index.isin(set(test_df["person"].tolist()))

    X_train, X_test = feature_df[train_mask], feature_df[test_mask]
    y_train, y_test = y_all[train_mask],       y_all[test_mask]

    print(f"X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    print(f"y_train distribution:\n{y_train.value_counts().to_string()}")
    print(f"y_test  distribution:\n{y_test.value_counts().to_string()}")

    return X_train, X_test, y_train, y_test, feature_df, label_to_int, int_to_label
