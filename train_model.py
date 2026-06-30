import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("data/loan_prediction.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Set plot style
sns.set_style("whitegrid")

# Count Plot - Loan Status
plt.figure(figsize=(6,4))
sns.countplot(x="Loan_Status", data=df)
plt.title("Loan Status Distribution")
plt.show()

# Count Plot - Gender
plt.figure(figsize=(6,4))
sns.countplot(x="Gender", data=df)
plt.title("Gender Distribution")
plt.show()

# Count Plot - Education
plt.figure(figsize=(6,4))
sns.countplot(x="Education", data=df)
plt.title("Education Distribution")
plt.show()

# Distribution Plot - Applicant Income
plt.figure(figsize=(8,5))
sns.histplot(df["ApplicantIncome"], bins=30, kde=True)
plt.title("Applicant Income Distribution")
plt.show()

# Distribution Plot - Loan Amount
plt.figure(figsize=(8,5))
sns.histplot(df["LoanAmount"], bins=30, kde=True)
plt.title("Loan Amount Distribution")
plt.show()
# -----------------------------
# Bivariate Analysis
# -----------------------------

# Education vs Loan Status
plt.figure(figsize=(6,4))
sns.countplot(x="Education", hue="Loan_Status", data=df)
plt.title("Education vs Loan Status")
plt.show()

# Gender vs Loan Status
plt.figure(figsize=(6,4))
sns.countplot(x="Gender", hue="Loan_Status", data=df)
plt.title("Gender vs Loan Status")
plt.show()

# Property Area vs Loan Status
plt.figure(figsize=(6,4))
sns.countplot(x="Property_Area", hue="Loan_Status", data=df)
plt.title("Property Area vs Loan Status")
plt.show()

# Credit History vs Loan Status
plt.figure(figsize=(6,4))
sns.countplot(x="Credit_History", hue="Loan_Status", data=df)
plt.title("Credit History vs Loan Status")
plt.show()

# Applicant Income vs Loan Amount
plt.figure(figsize=(8,5))
sns.scatterplot(x="ApplicantIncome", y="LoanAmount", data=df)
plt.title("Applicant Income vs Loan Amount")
plt.show()
# -----------------------------
# Multivariate Analysis
# -----------------------------

# Correlation Heatmap
plt.figure(figsize=(10, 8))

# Select only numerical columns
numeric_df = df.select_dtypes(include=['int64', 'float64'])

sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', linewidths=0.5)

plt.title("Correlation Heatmap")
plt.show()

# Pair Plot
sns.pairplot(
    df[[
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History"
    ]]
)

plt.show()
# ===============================
# DATA PREPROCESSING
# ===============================

print("\n========== DATA PREPROCESSING ==========")

# Check missing values
print("\nMissing Values Before Handling:")
print(df.isnull().sum())

# Fill categorical columns with mode
df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
df["Married"] = df["Married"].fillna(df["Married"].mode()[0])
df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])

# Fill numerical columns with mean
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].mean())
df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mean())
df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mean())

# Check duplicates
print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Check missing values after preprocessing
print("\nMissing Values After Handling:")
print(df.isnull().sum())

# Display dataset shape
print("\nDataset Shape After Preprocessing:")
print(df.shape)
# ===============================
# DATA BALANCING
# ===============================

print("\n========== DATA BALANCING ==========")

# Display class distribution
print(df["Loan_Status"].value_counts())

# Percentage distribution
print("\nPercentage Distribution:")
print(df["Loan_Status"].value_counts(normalize=True) * 100)

# Visualize class distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Loan_Status", data=df)
plt.title("Loan Status Class Distribution")
plt.xlabel("Loan Status")
plt.ylabel("Count")
plt.show()
# ===============================
# FEATURE ENCODING & SCALING
# ===============================

from sklearn.preprocessing import LabelEncoder, StandardScaler

print("\n========== FEATURE ENCODING ==========")

# Create LabelEncoder object
le = LabelEncoder()

# Encode categorical columns
categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]

for column in categorical_columns:
    df[column] = le.fit_transform(df[column])

print("\nEncoded Dataset:")
print(df.head())

# Remove Loan_ID because it is not useful for prediction
df = df.drop("Loan_ID", axis=1)

# Split features and target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

# Scale numerical features
scaler = StandardScaler()

numerical_columns = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

X[numerical_columns] = scaler.fit_transform(X[numerical_columns])

print("\nScaled Features:")
print(X.head())
# ===============================
# TRAIN TEST SPLIT
# ===============================

from sklearn.model_selection import train_test_split

print("\n========== TRAIN TEST SPLIT ==========")

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training Features Shape :", X_train.shape)
print("Testing Features Shape  :", X_test.shape)
print("Training Labels Shape   :", y_train.shape)
print("Testing Labels Shape    :", y_test.shape)
# ===============================
# DECISION TREE CLASSIFIER
# ===============================

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\n========== DECISION TREE ==========")

# Create model
dt_model = DecisionTreeClassifier(random_state=42)

# Train model
dt_model.fit(X_train, y_train)

# Predict
y_pred_dt = dt_model.predict(X_test)

# Accuracy
dt_accuracy = accuracy_score(y_test, y_pred_dt)

print("Decision Tree Accuracy:", round(dt_accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_dt))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))
# ===============================
# RANDOM FOREST CLASSIFIER
# ===============================

from sklearn.ensemble import RandomForestClassifier

print("\n========== RANDOM FOREST ==========")

# Create model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Predict
y_pred_rf = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("Random Forest Accuracy:", round(rf_accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))
# ===============================
# K-NEAREST NEIGHBORS (KNN)
# ===============================

from sklearn.neighbors import KNeighborsClassifier

print("\n========== KNN CLASSIFIER ==========")

# Create model
knn_model = KNeighborsClassifier(n_neighbors=5)

# Train model
knn_model.fit(X_train, y_train)

# Predict
y_pred_knn = knn_model.predict(X_test)

# Accuracy
knn_accuracy = accuracy_score(y_test, y_pred_knn)

print("KNN Accuracy:", round(knn_accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_knn))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_knn))
# ===============================
# XGBOOST CLASSIFIER
# ===============================

from xgboost import XGBClassifier

print("\n========== XGBOOST CLASSIFIER ==========")

# Create model
xgb_model = XGBClassifier(
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42
)

# Train model
xgb_model.fit(X_train, y_train)

# Predict
y_pred_xgb = xgb_model.predict(X_test)

# Accuracy
xgb_accuracy = accuracy_score(y_test, y_pred_xgb)

print("XGBoost Accuracy:", round(xgb_accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_xgb))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_xgb))
# ===============================
# MODEL COMPARISON & SAVE
# ===============================

import joblib

print("\n========== MODEL COMPARISON ==========")

print(f"Decision Tree Accuracy : {dt_accuracy*100:.2f}%")
print(f"Random Forest Accuracy : {rf_accuracy*100:.2f}%")
print(f"KNN Accuracy           : {knn_accuracy*100:.2f}%")
print(f"XGBoost Accuracy       : {xgb_accuracy*100:.2f}%")

# Save the best model
joblib.dump(rf_model, "model.pkl")

# Save the scaler
joblib.dump(scaler, "scaler.pkl")

print("\nBest Model: Random Forest")
print("Model and Scaler saved successfully")