"""Recommendations for a new ("dummy") user."""

import numpy as np


def dummy_user(model, movies, stars, n_iterations=10):
    """Bias and trait vector of a new user who rated movies, with the movies fixed."""
    v = model.movie_vector[movies]
    b_i = model.movie_biases[movies]
    r = np.array(stars, dtype=float)
    k = v.shape[1]
    u = np.zeros(k)
    b = 0.0
    for _ in range(n_iterations):
        b = model.lambd * np.sum(r - (v @ u + b_i))
        b /= model.lambd * len(r) + model.gamma
        matrix = model.lambd * v.T @ v + model.tau * np.identity(k)
        u = np.linalg.solve(matrix, model.lambd * v.T @ (r - b - b_i))
    return b, u


def recommend(
    model, u, seen, n_ratings_per_movie, bias_weight=0.05, min_ratings=100, top=10
):
    """Indices of the best movies by u^T v_n + bias_weight * b_n.

    Movies already seen or with less than min_ratings ratings are removed.
    """
    score_for_item = model.movie_vector @ u + bias_weight * model.movie_biases
    score_for_item[n_ratings_per_movie < min_ratings] = -np.inf
    score_for_item[seen] = -np.inf
    return np.argsort(-score_for_item)[:top]
