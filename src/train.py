from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def train_model(df, model):
    print("📊 Training model...")

    X = df[['temperature', 'vibration', 'current']]
    y = df['failure']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("\n🎯 Model Accuracy:", round(acc * 100, 2), "%")
    print("\n📄 Classification Report:\n", classification_report(y_test, y_pred))

    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    print("💾 Model saved in models/model.pkl\n")

    return model, X_test, y_test, y_pred