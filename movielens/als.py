"""ALS for the model r_mn ~ N(u_m^T v_n + b_m + b_n, 1 / lambd).

Notation of the slides: lambd = noise precision, gamma = prior precision of the
biases, tau = prior precision of the trait vectors.
"""

import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

SEED = 0


@dataclass
class Model:
    """The parameters, the hyperparameters and the training history."""

    user_biases: np.ndarray
    movie_biases: np.ndarray
    user_vector: np.ndarray
    movie_vector: np.ndarray
    lambd: float
    gamma: float
    tau: float
    history: dict = field(default_factory=dict)

    @property
    def parameters(self):
        return self.user_biases, self.movie_biases, self.user_vector, self.movie_vector


@njit(parallel=True)
def update_user(
    data_by_user,
    user_biases,
    movie_biases,
    user_vector,
    movie_vector,
    lambd,
    gamma,
    tau,
):
    """Update the bias and then the trait vector of every user, movies fixed."""
    start, movies, ratings = data_by_user
    k = user_vector.shape[1]
    for m in prange(len(start) - 1):
        # 1. user bias
        bias = 0.0
        item_counter = 0
        for j in range(start[m], start[m + 1]):
            n = movies[j]
            dot = np.dot(user_vector[m], movie_vector[n])
            bias += lambd * (ratings[j] - (dot + movie_biases[n]))
            item_counter += 1
        user_biases[m] = bias / ((lambd * item_counter) + gamma)

        # 2. user trait vector: solve
        # (lambd * sum v v^T + tau I) u = lambd * sum v (r - b_u - b_i)
        if k > 0:
            matrix = tau * np.identity(k)
            vector = np.zeros(k)
            for j in range(start[m], start[m + 1]):
                n = movies[j]
                r = ratings[j] - user_biases[m] - movie_biases[n]
                for a in range(k):
                    vector[a] += lambd * movie_vector[n, a] * r
                    for b in range(k):
                        matrix[a, b] += lambd * movie_vector[n, a] * movie_vector[n, b]
            user_vector[m] = np.linalg.solve(matrix, vector)


def update_movie(
    data_by_movie,
    movie_biases,
    user_biases,
    movie_vector,
    user_vector,
    lambd,
    gamma,
    tau,
):
    """Same update with the roles of users and movies swapped."""
    update_user(
        data_by_movie,
        movie_biases,
        user_biases,
        movie_vector,
        user_vector,
        lambd,
        gamma,
        tau,
    )


@njit(parallel=True)
def squared_errors(data_by_user, user_biases, movie_biases, user_vector, movie_vector):
    """Sum of (r - prediction)^2 for each user."""
    start, movies, ratings = data_by_user
    errors = np.zeros(len(start) - 1)
    for m in prange(len(start) - 1):
        for j in range(start[m], start[m + 1]):
            n = movies[j]
            prediction = user_biases[m] + movie_biases[n]
            prediction += np.dot(user_vector[m], movie_vector[n])
            errors[m] += (ratings[j] - prediction) ** 2
    return errors


def rmse_compute(data_by_user, model):
    return np.sqrt(
        squared_errors(data_by_user, *model.parameters).sum() / len(data_by_user[1])
    )


def loss_compute(data_by_user, model):
    """lambd/2 * squared errors + gamma/2 * sum b^2 + tau/2 * sum (||u||^2 + ||v||^2)"""
    loss = 0.5 * model.lambd * squared_errors(data_by_user, *model.parameters).sum()
    loss += 0.5 * model.gamma * np.sum(model.user_biases**2)
    loss += 0.5 * model.gamma * np.sum(model.movie_biases**2)
    loss += 0.5 * model.tau * np.sum(model.user_vector**2)
    loss += 0.5 * model.tau * np.sum(model.movie_vector**2)
    return loss


def init_model(n_users, n_movies, k, lambd, gamma, tau):
    """Biases at 0, trait vectors ~ N(0, 0.1^2) (at 0 they would stay at 0)."""
    generator = np.random.RandomState(SEED)
    return Model(
        user_biases=np.zeros(n_users),
        movie_biases=np.zeros(n_movies),
        user_vector=generator.normal(0, 0.1, (n_users, k)),
        movie_vector=generator.normal(0, 0.1, (n_movies, k)),
        lambd=lambd,
        gamma=gamma,
        tau=tau,
    )


def train_model(
    data_by_user,
    data_by_movie,
    test_data,
    k,
    lambd,
    gamma,
    tau,
    n_iterations,
    verbose=False,
):
    """Run ALS and return the model; model.history has the loss and the RMSE."""
    model = init_model(
        len(data_by_user[0]) - 1, len(data_by_movie[0]) - 1, k, lambd, gamma, tau
    )
    history = {"loss": [], "train_rmse": [], "test_rmse": [], "seconds": []}
    model.history = history
    b_u, b_i, u, v = model.parameters

    for i in range(n_iterations):
        t0 = time.time()
        update_user(data_by_user, b_u, b_i, u, v, lambd, gamma, tau)
        update_movie(data_by_movie, b_i, b_u, v, u, lambd, gamma, tau)
        history["seconds"].append(time.time() - t0)
        record_history(history, data_by_user, test_data, model, loss_compute)
        if verbose:
            print_history(history, i)
    return model


def record_history(history, data_by_user, test_data, model, loss_function):
    history["loss"].append(loss_function(data_by_user, model))
    history["train_rmse"].append(rmse_compute(data_by_user, model))
    if test_data is not None:
        history["test_rmse"].append(rmse_compute(test_data, model))


def print_history(history, i):
    text = f"Iteration {i + 1}: Train Loss = {history['loss'][i]:.1f}"
    text += f", Train RMSE = {history['train_rmse'][i]:.4f}"
    if history["test_rmse"]:
        text += f", Test RMSE = {history['test_rmse'][i]:.4f}"
    print(text + f", time = {history['seconds'][i]:.1f}s")
