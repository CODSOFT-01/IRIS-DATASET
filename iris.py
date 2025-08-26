# Iris Flower Classification Project

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# ========= STEP 1: Load Dataset =========
iris = load_iris()
X = iris.data
y = iris.target

# Convert to DataFrame for better visualization
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = y
df['species'] = df['species'].map({0:'setosa', 1:'versicolor', 2:'virginica'})

print("Iris Dataset Sample:")
print(df.head())

# ========= STEP 2: Train-Test Split =========
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ========= STEP 3: Train Model =========
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# ========= STEP 4: Predictions =========
y_pred = model.predict(X_test)

# ========= STEP 5: Evaluation =========
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Performance 📊")
print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))

# ========= STEP 6: Confusion Matrix =========
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, cmap="Blues", xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ========= STEP 7: Test with Custom Input =========
sample = np.array([[5.1, 3.5, 1.4, 0.2]])  # Example measurement
prediction = model.predict(sample)
print("\nCustom Sample:", sample)
print("Predicted Species:", iris.target_names[prediction][0])
