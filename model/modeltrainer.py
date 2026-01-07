import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib  # for saving the model

# Load the dataset
data = pd.read_csv("hand_data.csv")

# Separate features and labels
gesture = data.drop("label", axis=1)
label = data["label"]

# Split into training/testing sets
X_train, X_test, y_train, y_test = train_test_split(gesture, label, test_size=0.2, random_state=42)

# Train the KNN classifier
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save the trained model
joblib.dump(model, "asl_knn_model.pkl")
print("Model saved as 'asl_knn_model.pkl'")
