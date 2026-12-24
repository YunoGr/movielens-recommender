import numpy as np
import pytest

from movielens.data import Ratings
from movielens.genres import make_genre_matrix, train_model_genre, update_genre


@pytest.fixture
def data():
    generator = np.random.default_rng(0)
    users, movies = np.where(generator.random((30, 20)) < 0.5)
    names = ["Action", "Comedy|Drama", "(no genres listed)", "Action|Comedy|Drama"]
    return Ratings(
        users=users.astype(np.int32),
        movies=movies.astype(np.int32),
        ratings=generator.integers(1, 11, len(users)) / 2,
        times=np.arange(len(users)),
        index_to_user=np.arange(30),
        index_to_movie=np.arange(20),
        movie_title={},
        movie_genres={n: names[n % 4] for n in range(20)},
    )


def test_genre_matrix(data):
    genres, genre_matrix = make_genre_matrix(data)
    assert genres == ["Action", "Comedy", "Drama"]
    assert np.allclose(genre_matrix[1], [0, 1 / np.sqrt(2), 1 / np.sqrt(2)])
    assert np.allclose(genre_matrix[2], 0)


def test_loss_goes_down(data):
    by_user, by_movie = data.make_data()
    _, genre_matrix = make_genre_matrix(data)
    model = train_model_genre(
        by_user, by_movie, None, genre_matrix, 3, 1.0, 1.0, 2.0, 0.5, 15
    )
    assert np.all(np.diff(model.history["loss"]) <= 1e-9)


def test_genre_updates_converge_to_the_exact_solution():
    """Repeated updates of the f_i give the joint least squares solution."""
    generator = np.random.default_rng(0)
    genre_matrix = generator.random((20, 4)) * (generator.random((20, 4)) < 0.6)
    movie_vector = generator.normal(size=(20, 3))
    tau, beta = 2.0, 0.5
    genre_vector = np.zeros((4, 3))
    for _ in range(300):
        update_genre(genre_vector, genre_matrix, movie_vector, tau, beta)
    matrix = tau * genre_matrix.T @ genre_matrix + beta * np.identity(4)
    exact = np.linalg.solve(matrix, tau * genre_matrix.T @ movie_vector)
    assert np.allclose(genre_vector, exact)


def test_movie_without_ratings_gets_the_mean_of_its_genres(data):
    keep = data.movies != 1
    by_user, by_movie = data.make_data(keep)
    _, genre_matrix = make_genre_matrix(data)
    model = train_model_genre(
        by_user, by_movie, None, genre_matrix, 3, 1.0, 1.0, 2.0, 0.5, 200
    )
    assert np.allclose(
        model.movie_vector[1], genre_matrix[1] @ model.genre_vector, atol=1e-3
    )
