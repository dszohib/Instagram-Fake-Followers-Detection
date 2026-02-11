import pandas as pd
import joblib

MODEL_PATH = "outputs/model/fake_followers_model.pkl"

def predict(X):
    model = joblib.load(MODEL_PATH)
    return model.predict(X), model.predict_proba(X)

if __name__ == "__main__":
    # Example prediction
    sample = pd.DataFrame([{
        "posts_count": 10,
        "followers": 500,
        "following": 100,
        "bio_length": 50,
        "profile_pic": 1,
        "engagement_rate": 2.5
    }])
    pred, prob = predict(sample)
    print("Prediction:", pred)
    print("Probability:", prob)
