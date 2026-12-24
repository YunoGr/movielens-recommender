import numpy as np
import pytest

from movielens.als import train_model
from movielens.data import Ratings, split_last, split_random


@pytest.fixture
def data():
    """A small random dataset: 30 users, 20 movies."""
    generator = np.random.default_rng(0)
    users, movies = np.where(generator.random((30, 20)) < 0.5)
    return Ratings(
        users=users.astype(np.int32),
        movies=movies.astype(np.int32),
        ratings=generator.integers(1, 11, len(users)) / 2,
        times=generator.permutation(len(users)),
        index_to_user=np.arange(30),
        index_to_movie=np.arange(20),
        movie_title={},
        movie_genres={},
    )


def test_index_twice_has_the_same_ratings(data):
    by_user, by_movie = data.make_data()
    triples_user = {
        (m, n, r)
        for m in range(30)
        for n, r in zip(*(x[by_user[0][m] : by_user[0][m + 1]] for x in by_user[1:]))
    }
    triples_movie = {
        (m, n, r)
        for n in range(20)
        for m, r in zip(*(x[by_movie[0][n] : by_movie[0][n + 1]] for x in by_movie[1:]))
    }
    assert triples_user == triples_movie
    assert len(triples_user) == len(data)


def test_split_last_keeps_the_most_recent_ratings(data):
    everything = np.ones(len(data), dtype=bool)
    is_test = split_last(data, everything, 0.2)
    for m in range(data.n_users):
        rows = data.users == m
        assert data.times[rows & is_test].min() > data.times[rows & ~is_test].max()


def test_split_random_stays_in_mask(data):
    mask = data.users < 15
    is_test = split_random(mask, 0.3, seed=0)
    assert is_test.any() and not (is_test & ~mask).any()


@pytest.mark.parametrize("k", [0, 3])
def test_loss_goes_down(data, k):
    by_user, by_movie = data.make_data()
    model = train_model(by_user, by_movie, None, k, 1.0, 1.0, 2.0, 15)
    assert np.all(np.diff(model.history["loss"]) <= 1e-9)


def test_movie_update_sets_the_gradient_to_zero(data):
    """After an update of the movies, dL/dv_n = 0 for every movie."""
    by_user, by_movie = data.make_data()
    model = train_model(by_user, by_movie, None, 3, 1.0, 1.0, 2.0, 3)
    b_u, b_i, u, v = model.parameters
    error = data.ratings - (
        np.sum(u[data.users] * v[data.movies], axis=1)
        + b_u[data.users]
        + b_i[data.movies]
    )
    gradient = model.tau * v
    np.add.at(gradient, data.movies, -model.lambd * error[:, None] * u[data.users])
    assert np.allclose(gradient, 0)
