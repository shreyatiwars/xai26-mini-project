import pandas as pd

def load_rdf_data():
    pd.set_option('display.max_colwidth', None)
    pd.set_option('display.max_columns', None)

    aifb_complete_df = pd.read_csv("../aifb-hetero/completeDataset.tsv", sep="\t")
    test_df = pd.read_csv("../aifb-hetero/testSet.tsv", sep="\t")
    training_set_df = pd.read_csv("../aifb-hetero/trainingSet.tsv", sep="\t")

    print(aifb_complete_df)
    print(test_df)
    print(training_set_df)

    return aifb_complete_df


if __name__ == "__main__":
    df = load_rdf_data()