
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Create Student Performance Dataset

data = {
    "StudentID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Name": ["Arun", "Priya", "Kumar", "Divya", "Rahul",
             "Meena", "Ravi", "Anu", "Sanjay", "Kavi"],
    "Department": ["CSE", "ECE", "CSE", "IT", "ECE",
                   "IT", "CSE", None, "ECE", "IT"],
    "StudyHours": [2, 3, 5, None, 4, 6, 3, 5, None, 7],
    "Marks": [45, 55, 75, 60, 65, 85, 50, 70, 68, 90]
}

df = pd.DataFrame(data)

# 1. Display First Five Rows & Shape

print("\n1. FIRST FIVE ROWS")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# 2. Identify Numeric & Categorical Columns

print("\n2. NUMERIC COLUMNS")
numeric_cols = df.select_dtypes(include="number").columns
print(list(numeric_cols))

print("\nCATEGORICAL COLUMNS")
categorical_cols = df.select_dtypes(include="object").columns
print(list(categorical_cols))

# 3. Find Missing Values & Duplicates

print("\n3. MISSING VALUES")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# 4. Handle Missing Values

# Fill StudyHours with median
df["StudyHours"] = df["StudyHours"].fillna(
    df["StudyHours"].median()
)

# Fill Department with mode
df["Department"] = df["Department"].fillna(
    df["Department"].mode()[0]
)

# Remove duplicate rows if any
df = df.drop_duplicates()

print("\n4. AFTER HANDLING MISSING VALUES")
print(df.isnull().sum())

# 5. Encode Categorical Column

df = pd.get_dummies(
    df,
    columns=["Department"],
    dtype=int
)

print("\n5. AFTER ENCODING")
print(df.head())


# 6. Select X and y

X = df.drop(columns=["StudentID", "Name", "Marks"])
y = df["Marks"]

print("\n6. INPUT FEATURES (X)")
print(X)

print("\nTARGET (y)")
print(y)

# 7. Split Training & Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n7. TRAINING AND TESTING DATA")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# 8. Preprocessing on Training Data Only

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print("\n8. AFTER SCALING")

print("Training Data:")
print(X_train)

print("\nTesting Data:")
print(X_test)

