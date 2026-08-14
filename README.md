# Comparative Study of 5 Supervised Learning Algorithms

## Project Overview

This project presents a comparative study of five supervised machine learning classification algorithms trained and evaluated on the same real-world dataset.

The main objective is to understand how different machine learning algorithm families perform on the same classification problem and to identify which models are better suited to the characteristics of the dataset.

The five algorithms compared in this project are:

1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (KNN)
4. Support Vector Machine (SVM)
5. Gaussian Naive Bayes

All models use the same dataset, train/test split, and evaluation metrics to make the comparison fair.

---

## Dataset

The project uses the **Breast Cancer Wisconsin dataset** available through Scikit-Learn.

The dataset contains:

- 569 samples
- 30 numerical input features
- 1 target variable

The target represents two classes:

- 0 – Malignant
- 1 – Benign

The features describe characteristics of cell nuclei computed from digitized images of breast mass samples.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Seaborn

---

## Project Workflow

The project follows these steps:

1. Load the Breast Cancer dataset.
2. Convert the dataset into a Pandas DataFrame.
3. Inspect the dataset.
4. Check for missing values.
5. Separate input features and target variable.
6. Split the dataset into training and testing sets.
7. Apply feature scaling using StandardScaler.
8. Train five supervised learning algorithms.
9. Generate predictions on the same test dataset.
10. Calculate Accuracy, Precision, Recall, and F1 Score.
11. Rank the models using F1 Score.
12. Generate a comparison chart.
13. Analyze the performance of the models.

---

## Train-Test Split

The same train/test split was used for all five algorithms.

- Training data: 80%
- Testing data: 20%
- Random state: 42
- Stratification: Applied

The resulting data sizes were:

- Training samples: 455
- Testing samples: 114
- Features: 30

Using the same split ensures that every model is evaluated on exactly the same unseen test data.

---

## Preprocessing

The dataset was checked for missing values before model training.

Feature scaling was performed using `StandardScaler`.

The scaler was fitted only on the training data and then used to transform both training and testing data.

This prevents information from the test set from leaking into the training process.

---

## Machine Learning Algorithms

### 1. Logistic Regression

Logistic Regression is a linear classification algorithm. It works well when the classes can be separated reasonably well using a linear decision boundary.

### 2. Decision Tree

Decision Tree creates a series of decision rules to separate different classes. It can model non-linear relationships and does not fundamentally require feature scaling.

### 3. K-Nearest Neighbors

KNN classifies a sample based on the classes of nearby training samples. Because it relies on distances between observations, feature scaling is important.

### 4. Support Vector Machine

SVM attempts to find an effective decision boundary between classes while maximizing the separation between them. Feature scaling is particularly important for SVM.

### 5. Gaussian Naive Bayes

Naive Bayes is a probabilistic classification algorithm based on Bayes' theorem. Gaussian Naive Bayes assumes that continuous features follow approximately Gaussian distributions within each class.

---

## Model Performance

The models were evaluated using Accuracy, Precision, Recall, and F1 Score.

| Rank | Model | Accuracy | Precision | Recall | F1 Score |
|---:|---|---:|---:|---:|---:|
| 1 | Logistic Regression | 0.982456 | 0.986111 | 0.986111 | 0.986111 |
| 2 | Support Vector Machine | 0.982456 | 0.986111 | 0.986111 | 0.986111 |
| 3 | K-Nearest Neighbors | 0.956140 | 0.958904 | 0.972222 | 0.965517 |
| 4 | Naive Bayes | 0.929825 | 0.944444 | 0.944444 | 0.944444 |
| 5 | Decision Tree | 0.912281 | 0.955882 | 0.902778 | 0.928571 |

---

## Comparison Chart

The following chart compares the F1 Scores of all five models.

![Model Comparison](model_comparison.png)

---

## Analysis of Results

### Best Performing Models

Logistic Regression and Support Vector Machine achieved the highest F1 Score of **0.986111**.

Both models also achieved an accuracy of approximately **98.25%**.

The strong performance of Logistic Regression suggests that the classes in this dataset are reasonably separable using a linear decision boundary. The dataset contains numerical features that capture useful patterns related to the target classes.

SVM also performed extremely well. SVM is effective when classes have a clear separation in feature space, and standardization helps SVM work effectively when different features have different numerical scales.

The similar performance of Logistic Regression and SVM suggests that the dataset contains relatively strong and structured patterns that these models can capture effectively.

### K-Nearest Neighbors

KNN achieved an F1 Score of **0.965517** and accuracy of approximately **95.61%**.

Its performance is strong, but slightly lower than Logistic Regression and SVM. KNN depends on distances between observations, so its performance can be affected by the local distribution of samples and the choice of neighborhood size.

### Naive Bayes

Naive Bayes achieved an F1 Score of **0.944444**.

Although it performed reasonably well, its assumptions about the independence of features may not perfectly match the relationships between the features in this dataset. Some features may contain correlated information, which can reduce the effectiveness of the Naive Bayes assumption.

### Worst Performing Model

Decision Tree achieved the lowest F1 Score of **0.928571** and accuracy of approximately **91.23%** among the five models.

A single Decision Tree can sometimes create splits that do not generalize as well to unseen data. Its performance can depend heavily on the structure of the tree and the chosen splitting decisions.

In this experiment, the Decision Tree performed worse than the other algorithms even though it can model non-linear relationships. This demonstrates that a more flexible model is not automatically better for every dataset.

---

## Conclusion

This experiment demonstrates that different supervised learning algorithms can produce noticeably different results when applied to the same dataset.

Logistic Regression and Support Vector Machine achieved the best overall performance in this experiment, with an F1 Score of **0.986111**.

KNN also performed well, while Naive Bayes achieved moderate performance. Decision Tree produced the lowest F1 Score among the five models tested.

The comparison shows why it is useful to evaluate multiple algorithm families instead of assuming that one model will always be the best.

Model selection should consider the structure of the dataset, preprocessing requirements, evaluation metrics, interpretability, computational cost, and the actual application requirements.

---

## Project Structure

```text
supervised_learning_comparison/
│
├── train.py
├── model_comparison.png
├── README.md
└── requirements.txt
