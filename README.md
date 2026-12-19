# Movie Recommendation System

AI Mini-Project implementing and comparing **Content-Based Filtering** and **Collaborative Filtering (SVD Matrix Factorization)** on the **MovieLens 100K** dataset.

## Algorithms Compared
1. **Content-Based Filtering (Cosine Similarity):** Converts movie genres into binary vectors and computes cosine similarity to recommend movies with similar genre profiles. Solves the item cold-start problem.
2. **Collaborative Filtering (Truncated SVD):** Builds a user-item rating matrix, normalizes ratings by subtracting each user's mean rating, and factorizes the matrix into latent features (`k=20`) to predict unseen ratings.

## Evaluation
- **Train/Test Split:** 80% training / 20% testing
- **Metric:** Root Mean Squared Error (RMSE)
- **Comparison:** Evaluates Truncated SVD against a Baseline User-Mean predictor to demonstrate improved rating prediction accuracy.

## Setup & Usage
```bash
pip install -r requirements.txt
python movie_recommender.py
