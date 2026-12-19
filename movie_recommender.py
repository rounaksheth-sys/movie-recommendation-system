from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

MOVIELENS_BASE_URL = "https://raw.githubusercontent.com/cfgranda/ps4ds/main/data/ml-100k"
GENRE_COLS = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
ITEM_COLS = [
    "movie_id", "title", "release_date", "video_release_date", "imdb_url",
] + GENRE_COLS


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp, open(dest, "wb") as out:
        out.write(resp.read())


def load_movielens_100k(cache_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download (if needed) and load MovieLens 100K ratings and movies DataFrames."""
    data_dir = (cache_dir or Path(__file__).resolve().parent) / "ml-100k"
    data_dir.mkdir(parents=True, exist_ok=True)
    ratings_path = data_dir / "u.data"
    movies_path = data_dir / "u.item"

    if not ratings_path.exists() or not movies_path.exists():
        print("Downloading MovieLens 100K dataset...")
        if not ratings_path.exists():
            _download_file(f"{MOVIELENS_BASE_URL}/u.data", ratings_path)
        if not movies_path.exists():
            _download_file(f"{MOVIELENS_BASE_URL}/u.item", movies_path)

    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    movies = pd.read_csv(
        movies_path,
        sep="|",
        names=ITEM_COLS,
        encoding="latin-1",
    )

    ratings = ratings[["user_id", "movie_id", "rating"]].drop_duplicates().copy()
    ratings["user_id"] = ratings["user_id"].astype(int)
    ratings["movie_id"] = ratings["movie_id"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)

    movies = (
        movies[["movie_id", "title"] + GENRE_COLS]
        .drop_duplicates(subset=["movie_id"])
        .sort_values("movie_id")
        .reset_index(drop=True)
    )
    movies["movie_id"] = movies["movie_id"].astype(int)
    movies[GENRE_COLS] = movies[GENRE_COLS].astype(float)
    return ratings, movies


ratings, movies = load_movielens_100k()
print(f"Loaded {len(ratings)} ratings across {len(movies)} movies!\n")

# 1. Content-Based Filtering (Genre Cosine Similarity)
genre_matrix = movies[GENRE_COLS].to_numpy()
content_sim = cosine_similarity(genre_matrix)


def recommend_content_based(movie_title: str, top_n: int = 5) -> list[str]:
    matches = movies[movies["title"].str.contains(movie_title, case=False, na=False, regex=False)]
    if matches.empty:
        return ["Movie not found"]
    idx = matches.index[0]
    sim_scores = [
        (i, score)
        for i, score in enumerate(content_sim[idx])
        if i != idx
    ]
    sim_scores.sort(key=lambda x: x[1], reverse=True)
    movie_indices = [i for i, _ in sim_scores[:top_n]]
    return movies["title"].iloc[movie_indices].tolist()


# 2. Collaborative Filtering Comparison (SVD vs. Baseline)
user_ids = np.sort(ratings["user_id"].unique())
movie_ids = np.sort(movies["movie_id"].unique())
user_to_idx = {uid: i for i, uid in enumerate(user_ids)}
movie_to_idx = {mid: i for i, mid in enumerate(movie_ids)}

train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)

n_users = len(user_ids)
n_movies = len(movie_ids)
train_matrix = np.zeros((n_users, n_movies), dtype=float)
for row in train_data.itertuples():
    train_matrix[user_to_idx[row.user_id], movie_to_idx[row.movie_id]] = row.rating

# Normalize by subtracting each user's mean rating (falling back to global mean for cold-start users)
user_counts = (train_matrix != 0).sum(axis=1)
global_mean = float(train_data["rating"].mean())
user_ratings_mean = np.divide(
    train_matrix.sum(axis=1),
    user_counts,
    out=np.full(n_users, global_mean, dtype=float),
    where=user_counts != 0,
)
matrix_demeaned = train_matrix - user_ratings_mean.reshape(-1, 1)
matrix_demeaned[train_matrix == 0] = 0.0

# Model A: Truncated SVD (Matrix Factorization)
k = min(20, min(train_matrix.shape) - 1)
U, sigma, Vt = svds(matrix_demeaned, k=k)
svd_preds = (U @ np.diag(sigma) @ Vt) + user_ratings_mean.reshape(-1, 1)

# Evaluate RMSE on Test Set
y_true, y_pred_svd, y_pred_baseline = [], [], []
for row in test_data.itertuples():
    u_idx = user_to_idx[row.user_id]
    m_idx = movie_to_idx[row.movie_id]
    y_true.append(row.rating)
    y_pred_svd.append(float(np.clip(svd_preds[u_idx, m_idx], 1.0, 5.0)))
    y_pred_baseline.append(float(user_ratings_mean[u_idx]))

rmse_svd = root_mean_squared_error(y_true, y_pred_svd)
rmse_base = root_mean_squared_error(y_true, y_pred_baseline)

print(f"Baseline User-Mean RMSE: {rmse_base:.4f}")
print(f"SVD Collaborative Filtering RMSE: {rmse_svd:.4f} (Lower is better)")


# 3. Generate Personalized Recommendations for a User via SVD
def recommend_for_user(user_id: int, top_n: int = 5) -> list[str]:
    if user_id not in user_to_idx:
        return [f"User {user_id} not found"]

    user_row = user_to_idx[user_id]
    already_rated = set(ratings.loc[ratings["user_id"] == user_id, "movie_id"].tolist())
    preds = svd_preds[user_row]

    recommendations = [
        (m_id, preds[movie_to_idx[m_id]])
        for m_id in movie_ids
        if m_id not in already_rated
    ]
    recommendations.sort(key=lambda x: x[1], reverse=True)
    top_ids = [m_id for m_id, _ in recommendations[:top_n]]
    return movies.set_index("movie_id").loc[top_ids, "title"].tolist()


print("\nContent-Based Recommendations for 'Toy Story':")
print(recommend_content_based("Toy Story"))

print("\nSVD Personalized Recommendations for User 10:")
print(recommend_for_user(10))
