import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/raw/instagram_followers.csv"

def preprocess_data(test_size=0.2, random_state=42):
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["follower_id", "label"])
    y = df["label"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preprocess_data()
    print("✅ Preprocessing Done!")
    print(X_train.head())
