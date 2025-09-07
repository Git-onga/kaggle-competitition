import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------
# 1. Load training data
# -------------------
data = pd.read_csv("Titanic/dataset/train.csv")

# Clean missing values
data['Age'].fillna(data["Age"].median(), inplace=True)
data['Cabin'].fillna("unknown", inplace=True)
data['Embarked'].fillna("S", inplace=True)

# Encode categorical features
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
data['Sex'] = le_sex.fit_transform(data['Sex'])
data['Embarked'] = le_embarked.fit_transform(data['Embarked'].astype(str))

# Define features/target
X = data.drop(["Survived", "PassengerId", "Name", "Ticket", "Cabin"], axis=1)
y = data["Survived"]

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------
# 2. Train model
# -------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Validate
y_pred_val = model.predict(X_val)
print("Validation Accuracy:", accuracy_score(y_val, y_pred_val))
print("\nClassification Report:\n", classification_report(y_val, y_pred_val))

# -------------------
# 3. Prepare test data for submission
# -------------------
test_data = pd.read_csv("Titanic/dataset/test.csv")

# Clean test dataset the same way
test_data['Age'].fillna(test_data["Age"].median(), inplace=True)
test_data['Cabin'].fillna("unknown", inplace=True)
test_data['Fare'].fillna(test_data["Fare"].median(), inplace=True)

# Use SAME encoders fitted on training
test_data['Sex'] = le_sex.transform(test_data['Sex'])
test_data['Embarked'] = le_embarked.transform(test_data['Embarked'].astype(str))

# Match features with training
X_test = test_data.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)

# Predict on test set
y_test_pred = model.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    "PassengerId": test_data["PassengerId"],
    "Survived": y_test_pred
})
submission.to_csv("Titanic/dataset/submission.csv", index=False)
print("✅ submission.csv file created!")
