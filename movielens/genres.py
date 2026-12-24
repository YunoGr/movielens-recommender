"""Practical 5: ALS with genre trait vectors.

v_n ~ N(F_n^(-1/2) * sum_{i in features(n)} f_i, 1 / tau),  f_i ~ N(0, 1 / beta)
"""

import time
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .als import (
    Model,
    init_model,
    loss_compute,
    print_history,
    record_history,
    update_user,
)

NO_GENRE = "(no genres listed)"


@dataclass
class GenreModel(Model):
    """The model of Practical 3, plus one trait vector per genre."""

    genre_vector: np.ndarray = None
    genre_matrix: np.ndarray = None
    beta: float = 1.0


def make_genre_matrix(data):
    """List of genres, and the matrix G with G[n, i] = F_n^(-1/2) if n has genre i.

    F_n is the number of genres of movie n. The prior mean of the movie vectors is
    then G @ genre_vector. A movie with no genre has a row of zeros.
    """
    genres_of_movie = [data.movie_genres[mid].split("|") for mid in data.index_to_movie]
    genres = sorted({g for names in genres_of_movie for g in names} - {NO_GENRE})
    genre_matrix = np.zeros((data.n_movies, len(genres)))
    for n, names in enumerate(genres_of_movie):
        for g in names:
            if g != NO_GENRE:
                genre_matrix[n, genres.index(g)] = 1 / np.sqrt(len(names))
    return genres, genre_matrix


@njit(parallel=True)
def update_movie_genre(
    data_by_movie,
    movie_biases,
    user_biases,
    movie_vector,
    user_vector,
    prior_vector,
    lambd,
    gamma,
    tau,
):
    """Same as update_movie, but the prior mean of v_n is prior_vector[n], not 0."""
    start, users, ratings = data_by_movie
    k = movie_vector.shape[1]
    for n in prange(len(start) - 1):
        # 1. movie bias (no change)
        bias = 0.0
        user_counter = 0
        for j in range(start[n], start[n + 1]):
            m = users[j]
            dot = np.dot(movie_vector[n], user_vector[m])
            bias += lambd * (ratings[j] - (dot + user_biases[m]))
            user_counter += 1
        movie_biases[n] = bias / ((lambd * user_counter) + gamma)

        # 2. movie trait vector: solve (lambd * sum u u^T + tau I) v
        #    = lambd * sum u (r - b_u - b_i) + tau * prior_vector
        matrix = tau * np.identity(k)
        vector = tau * prior_vector[n]
        for j in range(start[n], start[n + 1]):
            m = users[j]
            r = ratings[j] - movie_biases[n] - user_biases[m]
            for a in range(k):
                vector[a] += lambd * user_vector[m, a] * r
                for b in range(k):
                    matrix[a, b] += lambd * user_vector[m, a] * user_vector[m, b]
        movie_vector[n] = np.linalg.solve(matrix, vector)


def update_genre(genre_vector, genre_matrix, movie_vector, tau, beta):
    """Update the genre vectors f_i one by one, movies fixed.

    f_i = tau * sum_n G[n, i] * (v_n - mean of v_n without genre i)
          / (tau * sum_n G[n, i]^2 + beta)
    """
    residual = movie_vector - genre_matrix @ genre_vector
    for i in range(len(genre_vector)):
        movies = np.where(genre_matrix[:, i] > 0)[0]
        weight = genre_matrix[movies, i]
        residual[movies] += np.outer(weight, genre_vector[i])  # remove genre i
        genre_vector[i] = tau * weight @ residual[movies]
        genre_vector[i] /= tau * np.sum(weight**2) + beta
        residual[movies] -= np.outer(weight, genre_vector[i])  # put it back


def loss_genre(data_by_user, model):
    """Loss of Practical 3 with the new prior on v_n, + beta/2 * sum ||f_i||^2."""
    loss = loss_compute(data_by_user, model)
    difference = model.movie_vector - model.genre_matrix @ model.genre_vector
    loss -= 0.5 * model.tau * np.sum(model.movie_vector**2)
    loss += 0.5 * model.tau * np.sum(difference**2)
    loss += 0.5 * model.beta * np.sum(model.genre_vector**2)
    return loss


def train_model_genre(
    data_by_user,
    data_by_movie,
    test_data,
    genre_matrix,
    k,
    lambd,
    gamma,
    tau,
    beta,
    n_iterations,
    verbose=False,
):
    """ALS: all the users, then all the movies, then all the genres."""
    base = init_model(
        len(data_by_user[0]) - 1, len(data_by_movie[0]) - 1, k, lambd, gamma, tau
    )
    model = GenreModel(
        *base.parameters,
        lambd,
        gamma,
        tau,
        genre_vector=np.zeros((genre_matrix.shape[1], k)),
        genre_matrix=genre_matrix,
        beta=beta,
    )
    history = {"loss": [], "train_rmse": [], "test_rmse": [], "seconds": []}
    model.history = history
    b_u, b_i, u, v = model.parameters

    for i in range(n_iterations):
        t0 = time.time()
        update_user(data_by_user, b_u, b_i, u, v, lambd, gamma, tau)
        prior = genre_matrix @ model.genre_vector
        update_movie_genre(data_by_movie, b_i, b_u, v, u, prior, lambd, gamma, tau)
        update_genre(model.genre_vector, genre_matrix, v, tau, beta)
        history["seconds"].append(time.time() - t0)
        record_history(history, data_by_user, test_data, model, loss_genre)
        if verbose:
            print_history(history, i)
    return model
