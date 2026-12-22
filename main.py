
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load Dataset
data = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    names=["label", "message"],
    encoding="latin-1"
)

print("Dataset Loaded Successfully!")
print(data.head())

# Step 2: Check Dataset
print("\nDataset Shape:", data.shape)
print("\nMissing Values:\n", data.isnull().sum())

# Step 3: Convert Labels
data["label"] = data["label"].map({"ham": 0, "spam": 1})

X = data["message"]
y = data["label"]

# Step 4: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 5: Create ML Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Step 6: Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Step 7: Make Predictions
y_pred = model.predict(X_test)

# Step 8: Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")
print("\nClassification Report:\n")
print(classification_report(
    y_test, y_pred, target_names=["Ham", "Spam"]
))

# Step 9: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("SMS Spam Detection - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# Step 10: Save Model
joblib.dump(model, "spam_model.pkl")

print("\nModel Saved Successfully!")

# Step 11: Test Custom Messages
messages = [
    "Congratulations! You have won a free prize. Call now!",
    "Hey, are we meeting today?",
    "URGENT! Claim your cash reward now!"
]

print("\nCustom Message Predictions:")

for message in messages:
    prediction = model.predict([message])[0]

    if prediction == 1:
        print(message, " --> SPAM")
    else:
        print(message, " --> HAM")
