"""
load_data.py
------------
Loads the AIFB label files (completeDataset, trainingSet, testSet)
and returns clean DataFrames with human-readable labels.
"""

import os as _os
import pandas as pd

DATA_DIR = _os.path.join(_os.path.dirname(__file__), "..", "aifb-hetero")

LABEL_MAP = {
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id1instance": "Business Info & Communication",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id2instance": "Efficient Algorithms",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id3instance": "Knowledge Management",
    "http://www.aifb.uni-karlsruhe.de/Forschungsgruppen/viewForschungsgruppeOWL/id4instance": "Complexity Management",
}


def load_rdf_data():
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.max_columns", None)

    complete_df = pd.read_csv(_os.path.join(DATA_DIR, "completeDataset.tsv"), sep="\t")
    train_df    = pd.read_csv(_os.path.join(DATA_DIR, "trainingSet.tsv"),    sep="\t")
    test_df     = pd.read_csv(_os.path.join(DATA_DIR, "testSet.tsv"),        sep="\t")

    for df in [complete_df, train_df, test_df]:
        df["label_name"] = df["label_affiliation"].map(LABEL_MAP).fillna("Other")
        df["person_id"]  = df["person"].apply(lambda x: x.split("/")[-1])

    print(f"Complete dataset : {len(complete_df)} persons")
    print(f"Training set     : {len(train_df)} persons")
    print(f"Test set         : {len(test_df)} persons")
    print(f"\nClass distribution (complete):\n{complete_df['label_name'].value_counts().to_string()}")

    return complete_df, train_df, test_df


if __name__ == "__main__":
    complete_df, train_df, test_df = load_rdf_data()
    print(complete_df[["person_id", "label_name"]].head(10))
