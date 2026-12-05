# The structure of this script was drafted with help from Claude (Anthropic, 2026). 
# It was reviewed after, ensuring that the process and reasons for decisions made were explainable and practical.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

# Importing the dataset
data = pd.read_csv("openfoodfacts_nutrition_final_2025-12-10.csv")
print("Rows at the start:", len(data))

# Mapping the features and cleaning the data
ENERGY = "energy-kcal_100g"
SUGAR = "sugars_100g"
SATFAT = "saturated-fat_100g"
SALT = "salt_100g"
PROTEIN = "proteins_100g"
nutrients = [ENERGY, SUGAR, SATFAT, SALT, PROTEIN]

# 1. Keep only products with a grade from A to E
df = data[data["nutriscore_grade"].isin(["a", "b", "c", "d", "e"])]
print("1. Has an A-E grade:           ", len(df))

# 2. Keep only products where all five nutrients are filled in
df = df.dropna(subset=nutrients)
print("2. All nutrients present:      ", len(df))

# 3. Remove drinks (Nutri-Score grades them with a different criteria)
is_drink = df["categories"].fillna("").str.lower().str.contains("beverage")
df = df[~is_drink]
print("3. Drinks removed:             ", len(df))

# 4. Remove impossible values (more than 900 kcal or 100 g per 100 g)
df = df[(df[ENERGY] <= 900) & (df[SUGAR] <= 100) & (df[SATFAT] <= 100)
        & (df[SALT] <= 100) & (df[PROTEIN] <= 100)]
print("4. Impossible values removed:  ", len(df))

# Target: three groups made from the five grades
df = df.copy()
df["group"] = df["nutriscore_grade"].map(
    {"a": "healthier", "b": "healthier", "c": "middle", "d": "less", "e": "less"})
print("\nGroup shares:\n", df["group"].value_counts(normalize=True).round(3))

X = df[nutrients]
y = df["group"]

# Splitting the database into training and testing
# Split: 70% to study when choosing cut-offs, 30% kept hidden for testing.
# random_state=42 makes the split the same every time the script is run.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=df["nutriscore_grade"])
print("\nTraining products:", len(X_train), " Test products:", len(X_test))

# Look at the training half only. This is the evidence for the cut-offs below.
grade_train = df.loc[X_train.index, "nutriscore_grade"]
print("\nMedian per 100 g for each Nutri-Score grade (training half):")
print(X_train.groupby(grade_train).median().round(2))

print("\nShare of each group above some candidate cut-offs (training half):")
for nutrient, cut in [(SUGAR, 20), (SATFAT, 8), (SALT, 2.0), (ENERGY, 500)]:
    share = (X_train[nutrient] >= cut).groupby(y_train).mean().round(3)
    print(f"  {nutrient} >= {cut}:", share.to_dict())

# Model 1 
# The rules are checked from the top, the first true rule wins.
class RuleChainModel:
    def __init__(self, name):
        self.name = name

    def predict(self, row):
        if row[SUGAR] >= 20:                      # very sugary
            return "less"
        if row[SATFAT] >= 8:                      # very high in saturated fat
            return "less"
        if row[SALT] >= 2.0:                      # very salty
            return "less"
        if row[ENERGY] >= 500:                    # very high in energy
            return "less"
        if row[ENERGY] < 150 and row[SATFAT] < 1.5 and row[SUGAR] < 6:
            return "healthier"                    # low in all of them
        
        return "middle"                           # no rule fired

    def predict_dataframe(self, X):
        return X.apply(self.predict, axis=1)

# Model 2
# Each nutrient band adds points, protein removes points
class PointsScoreModel:
    def __init__(self, name):
        self.name = name

    def score(self, row):
        points = 0
        for cut in (150, 300, 450):               # energy (kcal)
            if row[ENERGY] >= cut:
                points += 1
        for cut in (5, 10, 20):                   # sugars (g)
            if row[SUGAR] >= cut:
                points += 1
        for cut in (2, 5, 8):                     # saturated fat (g)
            if row[SATFAT] >= cut:
                points += 1
        for cut in (0.3, 0.9, 1.5):               # salt (g)
            if row[SALT] >= cut:
                points += 1
        for cut in (5, 8):                        # protein (g) is good
            if row[PROTEIN] >= cut:
                points -= 1
        return points

    def predict(self, row):
        points = self.score(row)
        if points >= 4:
            return "less"
        if points >= 2:
            return "middle"
        return "healthier"

    def predict_dataframe(self, X):
        return X.apply(self.predict, axis=1)

model1 = RuleChainModel("Model 1: Rule chain")
model2 = PointsScoreModel("Model 2: Points score")

# Predictions on the hidden test products (the test half is used once)
pred1 = model1.predict_dataframe(X_test)
pred2 = model2.predict_dataframe(X_test)
pred_baseline = pd.Series("less", index=X_test.index)   # always says "less"

# Evaluates all models in the same way. The three groups count equally
# (macro average) so the small groups are not ignored.
def evaluate(y_true, y_pred, name):
    return {"Model": name,
            "Accuracy (%)": round(accuracy_score(y_true, y_pred) * 100, 2),
            "Precision (%)": round(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100, 2),
            "Recall (%)": round(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100, 2),
            "F1 (%)": round(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100, 2)}

results = pd.DataFrame([evaluate(y_test, pred_baseline, "Baseline: always less"),
                        evaluate(y_test, pred1, model1.name),
                        evaluate(y_test, pred2, model2.name)])
print("\nTest results:\n", results.to_string(index=False))

# Chart 1: the evidence for the cut-offs (training half)
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for a, nutrient in zip(ax, [SUGAR, SATFAT, SALT, ENERGY]):
    medians = X_train[nutrient].groupby(grade_train).median()
    a.bar([g.upper() for g in medians.index], medians.values)
    a.set_title("Median " + nutrient)
    a.set_xlabel("Nutri-Score grade")
plt.tight_layout()
plt.savefig("chart1_cutoffs.png", dpi=150)
plt.close()

# Chart 2: metrics side by side
metrics = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)"]
plt.figure(figsize=(9, 5))
for i, (_, row) in enumerate(results.iterrows()):
    plt.bar([p + i * 0.27 for p in range(len(metrics))], row[metrics].astype(float),
            width=0.27, label=row["Model"])
plt.xticks([p + 0.27 for p in range(len(metrics))], metrics)
plt.ylabel("Percentage (%)")
plt.ylim(0, 100)
plt.title("Rule-based models: test performance")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("chart2_metrics.png", dpi=150)
plt.close()

# Chart 3: confusion matrices (rows = true group, columns = predicted group)
labels = ["healthier", "middle", "less"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, model, pred, colour in [(ax[0], model1, pred1, "Blues"), (ax[1], model2, pred2, "Greens")]:
    cm = confusion_matrix(y_test, pred, labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=a, cmap=colour, colorbar=False)
    a.set_title(model.name)
plt.tight_layout()
plt.savefig("chart3_confusionmatrices.png", dpi=150)
plt.close()