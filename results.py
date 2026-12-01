import pandas


dataframe = pandas.read_csv("results.csv")

OUTPUT_DIR = "results" / "tables"


def normalize_length(length):
    if 250 <= length <= 260:
        return 256

    if 990 <= length <= 1010:
        return 1024

    if 4070 <= length <= 4100:
        return 4096

    return length


# Analyze accuracy on distractors

distractor_types = ["Free", "Neutral Prose", "Competing Project"]

results = {}

for distractor in distractor_types:
    subset = dataframe[dataframe["Distractor Type"] == distractor]

    accuracy = subset.groupby("Model")["Correct"].mean() * 100

    results[distractor] = accuracy

results = pandas.DataFrame(results)

results.to_csv(OUTPUT_DIR / "Model accuracy on Distractors.csv")

# Analyze accuracy on competing projects

competing = dataframe[dataframe["Distractor Type"] == "Competing Project"]

competing["Length"] = competing["Length"].apply(normalize_length)

analysis = (
    competing
    .groupby(["Model", "Length", "Position"])["Correct"]
    .agg(["mean", "count"])
    .reset_index()
)

analysis["Accuracy (%)"] = analysis["mean"] * 100
analysis = analysis.drop(columns = ["mean"])

analysis.to_csv(OUTPUT_DIR / "Model accuray on Competing Projects.csv", index = False)

# Analyze error percetange on competing projectss

errors = competing.dropna(subset=["Error"])

error_distribution = (
    errors.groupby("Model")["Error"]
    .value_counts(normalize=True)
    .mul(100)
    .unstack(fill_value=0)
)

error_distribution.round(2).to_csv(OUTPUT_DIR / "Model error percentage on Competing Projects.csv")
