import os
import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report


# setup

path = kagglehub.dataset_download("kumargh/pimaindiansdiabetescsv")

# adding headers to the dataset
pima_sutun_isimleri = [
    'pregnancies', 'glucose', 'bloodpressure', 'skinthickness', 
    'insulin', 'bmi', 'diabetespedigreefunction', 'age', 'outcome'
]

csv_dosyasi = os.listdir(path)[0] 
df = pd.read_csv(os.path.join(path, csv_dosyasi), header=None, names=pima_sutun_isimleri)

print(df.head())


# 0 cleanup

cols_zero = ['glucose', 'bloodpressure', 'skinthickness', 'insulin', 'bmi']

for col in cols_zero:
    df[col] = df[col].replace(0, np.nan)         
    df[col] = df[col].fillna(df[col].median())    



# EDA


plt.figure(figsize=(10, 8))
correlation_matrix = df.corr(method='pearson') 
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Kumar's Pima Dataset - Pearson Correlation Matrix")
plt.show() 


# PCA

X = df.drop(columns=['outcome'])
y = df['outcome']

# standard form and scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# graph 
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='bwr', alpha=0.7)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA - 2D Projection of Kumar Dataset')
plt.colorbar(label='Diabetes Outcome (0: Healthy, 1: Diabetes)')
plt.show() 


# clustering

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

# another step
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans_labels, cmap='viridis', alpha=0.7)
plt.title('K-Means Clustering Results on PCA Space')
plt.show() 


# classification and 

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Model A: K-Nearest Neighbors (K-NN)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_preds = knn.predict(X_test)
print("=== K-NN MODEL RESULTS ===")
print(classification_report(y_test, knn_preds))

# Model B: Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_preds = dt.predict(X_test)
print("\n=== DECISION TREE MODEL RESULTS ===")
print(classification_report(y_test, dt_preds))

# Model C: Support Vector Machines (SVM)
svm = SVC(kernel='linear', random_state=42)
svm.fit(X_train, y_train)
svm_preds = svm.predict(X_test)
print("\n=== SVM MODEL RESULTS ===")
print(classification_report(y_test, svm_preds)) 