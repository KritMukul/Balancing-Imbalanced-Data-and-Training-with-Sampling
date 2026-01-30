# Credit Card Fraud Sampling & Modeling

This project balances a heavily imbalanced credit-card fraud dataset, applies multiple sampling strategies, and benchmarks several classifiers to understand which combinations yield the best fraud detection accuracy.

## Project Flow
- Load source data (Creditcard_data.csv) and inspect class imbalance.
- Oversample minority class to build a balanced dataset (df_balanced).
- Baseline model training on the balanced dataset with five classifiers: Logistic Regression, Decision Tree, Random Forest, SVM, KNN.
- Apply five sampling techniques on the balanced data (30% sample each): Simple Random, Systematic, Stratified, Cluster (K-Means), Bootstrap.
- Train the same five models on each sampled subset and record accuracy (25 combinations).
- Summarize and visualize results (tables + heatmaps + bar/line plots) to identify best model per sampling technique and overall best pairing.

## Visualizations from the Notebook

The notebook contains the following key visualizations:

### 1. Class Distribution - Before Oversampling
Bar chart showing the severe class imbalance in the original dataset:

![Class Distribution Before Oversampling](class_distribution_before.png)

### 2. Class Distribution - After Oversampling  
Bar chart showing the balanced class distribution after oversampling:

![Class Distribution After Oversampling](class_distribution_after.png)

### 3. Before vs After Comparison
Side-by-side bar charts comparing class distribution before and after oversampling:

![Class Distribution Comparison](class_distribution_comparison.png)

### 5×5 Accuracy Table (Sampling Technique × Model)

| Sampling Technique | Logistic Regression | Decision Tree | Random Forest | SVM    | KNN    |
|--------------------|---------------------|---------------|---------------|--------|--------|
| Simple Random      | 91.30%              | 97.83%        | 100.00%       | 95.65% | 94.57% |
| Systematic         | 92.39%              | 96.74%        | 100.00%       | 97.83% | 97.83% |
| Stratified         | 93.48%              | 100.00%       | 100.00%       | 96.74% | 91.30% |
| Cluster            | 97.30%              | 98.20%        | 100.00%       | 98.20% | 98.20% |
| Bootstrap          | 90.22%              | 96.74%        | 100.00%       | 95.65% | 94.57% |

### Best Sampling Technique for Each Model

- **Logistic Regression**: Cluster Sampling (97.30%)
- **Decision Tree**: Stratified Sampling (100.00%)
- **Random Forest**: All sampling techniques (100.00%)
- **SVM**: Cluster Sampling (98.20%)
- **KNN**: Cluster Sampling (98.20%)

### Best Model for Each Sampling Technique

- **Simple Random Sampling**: Random Forest (100.00%)
- **Systematic Sampling**: Random Forest (100.00%)
- **Stratified Sampling**: Decision Tree or Random Forest (100.00%)
- **Cluster Sampling**: Random Forest (100.00%)
- **Bootstrap Sampling**: Random Forest (100.00%)

### Overall Best Combination

**Sampling Technique**: Simple Random (or Stratified, Cluster, Bootstrap)  
**Model**: Random Forest  
**Accuracy**: 100.00%

**Note**: Random Forest achieved perfect accuracy (100%) across all five sampling techniques, demonstrating exceptional robustness to different sampling methods.
## Key Artifacts (generated when running the notebook)
- Accuracy table for the balanced-data baselines (per model).
- 5×5 accuracy matrix (Sampling Technique × Model) and heatmap highlighting strongest combinations.
- Bar plots: model accuracies; scatter/line plots: accuracy vs training time; summary bar charts for average performance by sampling technique and by model.
- Confusion matrices for all models on the balanced baseline.
- Text summaries: best sampling for each model, best model for each sampling method, overall best combination, and consistency (variance) checks.

## How to Run
1. Open the notebook: [oversampling_notebook.ipynb](oversampling_notebook.ipynb).
2. Run cells in order. Ensure `Creditcard_data.csv` is present in the same folder.
3. After execution, scroll to Part 2 (Sampling Techniques Comparison) to view the 5×5 results and visualizations.

