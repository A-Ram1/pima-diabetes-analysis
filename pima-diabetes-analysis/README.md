# Pima Indians Diabetes Analysis & Predictive Modeling

An end-to-end data analysis and machine learning pipeline built on the Pima Indians Diabetes dataset, combining clinical data preprocessing, dimensionality reduction, supervised classification, and unsupervised clustering.

## Key Methodology & Pipeline

1. **Data Preprocessing & Feature Engineering:**
   - Handled physiologically invalid zero (`0`) entries in clinical features (Glucose, Blood Pressure, Skin Thickness, Insulin, BMI) via median imputation.
   - Applied feature standardization (`StandardScaler`) prior to distance-based modeling and dimensionality reduction.
2. **Exploratory Analysis & Dimensionality Reduction:**
   - Evaluated feature relationships using correlation heatmaps.
   - Implemented **Principal Component Analysis (PCA)** to examine variance retention and lower-dimensional separability.
3. **Supervised Learning:**
   - Trained and evaluated **K-Nearest Neighbors (KNN)**, **Decision Trees**, and **Support Vector Machines (SVM)**, achieving ~75% classification accuracy.
   - Assessed model trade-offs across **Precision, Recall, and F1-score**.
4. **Unsupervised Learning:**
   - Applied **K-Means clustering** to explore natural patient groupings without target labels.

## Tech Stack
- **Language:** Python
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

## How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/A-Ram1/pima-diabetes-analysis.git](https://github.com/A-Ram1/pima-diabetes-analysis.git)
   cd pima-diabetes-analysis
## Exploratory Data Analysis & Results

### Feature Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)

### PCA & K-Means Clustering
![PCA Clusters](images/pca_clusters.png)