import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os
from preprocess import preprocess_data

MODEL_PATH = "outputs/model/fake_followers_model.pkl"
METRICS_PATH = "outputs/metrics/model_metrics.csv"

def train_model():
    X_train, X_test, y_train, y_test = preprocess_data()

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Save metrics
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    metrics_df = pd.DataFrame(report).transpose()
    os.makedirs("outputs/metrics", exist_ok=True)
    metrics_df.to_csv(METRICS_PATH, index=True)

    # Save model
    os.makedirs("outputs/model", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("✅ Model trained and saved successfully!")
    print("📍 Model Path:", MODEL_PATH)
    print("📍 Metrics Path:", METRICS_PATH)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_model()
