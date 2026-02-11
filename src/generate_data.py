import pandas as pd
import random
import os

def generate_instagram_followers(n=1000):
    random.seed(42)
    
    data = []
    for i in range(n):
        follower_id = i + 1
        posts_count = random.randint(0, 500)
        followers = random.randint(50, 10000)
        following = random.randint(20, 2000)
        bio_length = random.randint(0, 300)
        profile_pic = random.choice([0, 1])  # 0 = no pic, 1 = has pic
        engagement_rate = round(random.uniform(0, 10), 2)  # likes+comments/followers %

        # Label 1 = Real, 0 = Fake (based on rules)
        label = 1 if (followers > 100 and posts_count > 5 and engagement_rate > 0.5 and profile_pic == 1) else 0

        data.append({
            "follower_id": follower_id,
            "posts_count": posts_count,
            "followers": followers,
            "following": following,
            "bio_length": bio_length,
            "profile_pic": profile_pic,
            "engagement_rate": engagement_rate,
            "label": label
        })
    
    return pd.DataFrame(data)


def main():
    df = generate_instagram_followers(n=1500)
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/instagram_followers.csv", index=False)
    print("✅ Dataset generated successfully at data/raw/instagram_followers.csv")
    print(df.head())


if __name__ == "__main__":
    main()
