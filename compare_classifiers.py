import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Load your dataset
df = pd.read_csv('dataset.csv')

# Clean column names (strip any leading or trailing spaces)
df.columns = df.columns.str.strip()

# Print column names to verify
print(f"Columns in the dataset: {df.columns}")

# Split the dataset into features (X) and target (y)
X = df.drop('Performance', axis=1)  # Dropping the 'Performance' column to create features
y = df['Performance']  # The 'Performance' column is the target

# Normalize features using StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Initialize classifiers
models = {
    'Logistic Regression': LogisticRegression(max_iter=200),
    'KNN': KNeighborsClassifier(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier()
}

results = {}
os.makedirs("visualizations", exist_ok=True)

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = acc

# Accuracy bar chart
plt.figure()
plt.bar(results.keys(), results.values(), color='skyblue')
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/accuracy_bar.png")

# Confusion matrix for Random Forest
rf_model = models["Random Forest"]
rf_preds = rf_model.predict(X_test)
cm = confusion_matrix(y_test, rf_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Random Forest Confusion Matrix")
plt.savefig("visualizations/confusion_matrix_rf.png")

# Confusion matrix for Logistic Regression
logreg_model = models["Logistic Regression"]
logreg_preds = logreg_model.predict(X_test)
cm_logreg = confusion_matrix(y_test, logreg_preds)
disp_logreg = ConfusionMatrixDisplay(confusion_matrix=cm_logreg)
disp_logreg.plot()
plt.title("Logistic Regression Confusion Matrix")
plt.savefig("visualizations/confusion_matrix_logreg.png")

# Decision tree diagram
plt.figure(figsize=(12, 8))
plot_tree(models["Decision Tree"], feature_names=X.columns, class_names=[str(c) for c in np.unique(y)], filled=True)
plt.title("Decision Tree Visualization")
plt.savefig("visualizations/decision_tree.png")

# Decision boundary (only if 2 features)
if X.shape[1] == 2:
    from matplotlib.colors import ListedColormap

    h = 0.02
    x_min, x_max = X.iloc[:, 0].min() - 1, X.iloc[:, 0].max() + 1
    y_min, y_max = X.iloc[:, 1].min() - 1, X.iloc[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    Z = models["KNN"].predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    cmap_light = ListedColormap(["#FFAAAA", "#AAFFAA", "#AAAAFF"])
    plt.figure()
    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.8)
    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, edgecolor="k", cmap=ListedColormap(["red", "green", "blue"]))
    plt.title("Decision Boundary (KNN)")
    plt.xlabel(X.columns[0])
    plt.ylabel(X.columns[1])
    plt.savefig("visualizations/decision_boundary_knn.png")

# Logistic Regression - Visualizing Coefficients
plt.figure(figsize=(8, 6))
plt.bar(X.columns, logreg_model.coef_[0], color='skyblue')
plt.title("Logistic Regression Coefficients")
plt.ylabel("Coefficient Value")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/logistic_regression_coefficients.png")

# Logistic Regression - Accuracy visualization
accuracy_logreg = results["Logistic Regression"]
plt.figure(figsize=(8, 6))
plt.bar(["Logistic Regression"], [accuracy_logreg], color='skyblue')
plt.title("Logistic Regression Accuracy")
plt.ylabel('Accuracy')
plt.tight_layout()
plt.savefig("visualizations/logreg_accuracy.png")

plt.show()  # Display all plots at once
