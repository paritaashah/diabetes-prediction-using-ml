import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Load dataset

path = r"C:\Users\hp\OneDrive\Desktop\diabetes_prediction_dataset(final).csv"

df = pd.read_csv(path)

print(df.head())
print(df.shape)

df1 = df[["age", "gender", "HbA1c_level",
          "blood_glucose_level", "diabetes"]].copy()
print(df1)

# Check gender values
print(df1["gender"].unique())
print(df1["gender"].value_counts())

# Check and remove duplicate rows
print("Duplicate rows:", df1.duplicated().sum())
df1 = df1.drop_duplicates(keep="first").copy()

# Convert categorical gender values into numerical columns
df2 = pd.get_dummies(df1, columns=["gender"], drop_first=False)

# Separate input and output
x = df2.drop("diabetes", axis=1)
y = df2["diabetes"]

print("Input")
print(x)
print("Output")
print(y)

# Split data into training and testing sets
# stratify=y keeps the diabetes/no-diabetes ratio similar in both sets.
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)

# Feature scaling
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
print("Scaling completed")

# Train Linear SVM model
model = SVC(kernel="linear")
model.fit(x_train, y_train)

# Make predictions
y_pred = model.predict(x_test)

print("Predictions completed.")
print(y_pred)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Print classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Diabetes", "Diabetes"],
    zero_division=0
))

# Create and display confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Diabetes", "Diabetes"]
)
display.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Linear SVM")
plt.tight_layout()
plt.show()

# Scatter plot: Blood Glucose Level vs HbA1c Level
plt.figure(figsize=(8, 6))

plt.scatter(
    df1[df1["diabetes"] == 0]["blood_glucose_level"],
    df1[df1["diabetes"] == 0]["HbA1c_level"],
    label="No Diabetes",
    alpha=0.5
)

plt.scatter(
    df1[df1["diabetes"] == 1]["blood_glucose_level"],
    df1[df1["diabetes"] == 1]["HbA1c_level"],
    label="Diabetes",
    alpha=0.5
)

plt.xlabel("Blood Glucose Level")
plt.ylabel("HbA1c Level")
plt.title("Blood Glucose Level vs HbA1c Level")
plt.legend()
plt.grid(True)
plt.show()
