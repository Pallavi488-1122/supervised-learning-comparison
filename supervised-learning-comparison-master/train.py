import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load dataset
data = load_breast_cancer()

# Convert features into DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add target column
df["target"] = data.target

# Display first 5 rows
print("\nFirst 5 rows:")
print(df.head())

# Dataset shape
print("\nDataset shape:")
print(df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Target distribution
print("\nTarget distribution:")
print(df["target"].value_counts())

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# FEATURES AND TARGET
# ==========================================

X = df.drop("target", axis=1)
y = df["target"]

# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# ==========================================
# FEATURE SCALING
# ==========================================

scaler = StandardScaler()

# Fit ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using the same scaler
X_test_scaled = scaler.transform(X_test)

print("\nScaled training data shape:", X_train_scaled.shape)
print("Scaled testing data shape:", X_test_scaled.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# ==========================================
# CREATE 5 MACHINE LEARNING MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(),
    "Naive Bayes": GaussianNB()
}

print("\nModels created successfully:")

for name in models:
    print("-", name)


# ==========================================
# TRAIN ALL 5 MODELS
# ==========================================

results = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train_scaled, y_train)

    # Make predictions
    y_pred = model.predict(X_test_scaled)

    # Store predictions
    results[name] = y_pred

    print(f"{name} training completed!")

print("\nAll 5 models trained successfully!")


# ==========================================
# MODEL EVALUATION
# ==========================================

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

evaluation_results = []

for name, y_pred in results.items():

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    evaluation_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

# Display results
results_df = pd.DataFrame(evaluation_results)

print("\n==========================================")
print("MODEL COMPARISON")
print("==========================================")

print(results_df.to_string(index=False))

# ==========================================
# RANK MODELS BY F1 SCORE
# ==========================================

ranking = results_df.sort_values(
    by="F1 Score",
    ascending=False
).reset_index(drop=True)

ranking["Rank"] = ranking.index + 1

# Put Rank as the first column
ranking = ranking[
    ["Rank", "Model", "Accuracy", "Precision", "Recall", "F1 Score"]
]

print("\n==========================================")
print("MODEL RANKING")
print("==========================================")

print(ranking.to_string(index=False))

# ==========================================
# MODEL COMPARISON CHART
# ==========================================

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["F1 Score"]
)

plt.xlabel("Machine Learning Model")
plt.ylabel("F1 Score")
plt.title("Comparison of 5 Supervised Learning Models")
plt.xticks(rotation=25)
plt.ylim(0, 1)

plt.tight_layout()

# Save chart
plt.savefig("model_comparison.png", dpi=300)

plt.show()

print("\nComparison chart saved as model_comparison.png")