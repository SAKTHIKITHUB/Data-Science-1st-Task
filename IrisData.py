# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import kagglehub

# Step 2: Download the dataset from kagglehub
path = kagglehub.dataset_download("saurabh00007/iriscsv")
print("Path to dataset files:", path)

# Step 3: Load dataset
csv_path = path + "/Iris.csv"
df = pd.read_csv(csv_path)

# Step 4: Explore dataset
print(df.head())
print(df.info())

# Step 5: Prepare the data
X = df.iloc[:, 1:5]  # SepalLength, SepalWidth, PetalLength, PetalWidth
y = df['Species']    # Target class

# Encode target labels (string to numeric)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Step 6: Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Step 7: Train the model (Random Forest)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 8: Predict and Evaluate
y_pred = model.predict(X_test)

print("\nAccuracy Score:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))
