"""Load MovieLens, index it by user and by movie, and split it."""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# folder name -> Kaggle dataset
KAGGLE_NAMES = {
    "ml-32m": "justsahil/movielens-32m",
    "ml-latest-small": "abhikjha/movielens-100k",
}


@dataclass
class Ratings:
    """All the ratings (one row = one rating) and the maps between ids and indices."""

    users: np.ndarray  # user index m of each rating
    movies: np.ndarray  # movie index n of each rating
    ratings: np.ndarray
    times: np.ndarray
    index_to_user: np.ndarray
    index_to_movie: np.ndarray
    movie_title: dict  # movieId -> title
    movie_genres: dict  # movieId -> "Adventure|Children|Fantasy"

    def __len__(self):
        return len(self.ratings)

    @property
    def n_users(self):
        return len(self.index_to_user)

    @property
    def n_movies(self):
        return len(self.index_to_movie)

    def title(self, n):
        return self.movie_title[self.index_to_movie[n]]

    def make_data(self, mask=None):
        """Index the ratings in mask twice: by user and by movie."""
        if mask is None:
            mask = np.ones(len(self), dtype=bool)
        users, movies, ratings = self.users[mask], self.movies[mask], self.ratings[mask]
        by_user = build_index(users, movies, ratings, self.n_users)
        by_movie = build_index(movies, users, ratings, self.n_movies)
        return by_user, by_movie


def find_folder(name):
    """Use data/<name>/ if it exists, otherwise download it from Kaggle."""
    folder = DATA_DIR / name
    if (folder / "ratings.csv").exists():
        return folder
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_NAMES[name])) / name


def load_ratings(name):
    """Load "ml-32m" or "ml-latest-small"."""
    folder = find_folder(name)
    ratings_df = pd.read_csv(folder / "ratings.csv")
    movies_df = pd.read_csv(folder / "movies.csv")

    index_to_user = np.sort(ratings_df["userId"].unique())
    index_to_movie = np.sort(ratings_df["movieId"].unique())
    return Ratings(
        users=np.searchsorted(index_to_user, ratings_df["userId"]).astype(np.int32),
        movies=np.searchsorted(index_to_movie, ratings_df["movieId"]).astype(np.int32),
        ratings=ratings_df["rating"].to_numpy(np.float64),
        times=ratings_df["timestamp"].to_numpy(),
        index_to_user=index_to_user,
        index_to_movie=index_to_movie,
        movie_title=dict(zip(movies_df["movieId"], movies_df["title"])),
        movie_genres=dict(zip(movies_df["movieId"], movies_df["genres"])),
    )


def build_index(rows, cols, values, n_rows):
    """Group the ratings by row (CSR format).

    The ratings of row i are cols[start[i]:start[i + 1]] and
    values[start[i]:start[i + 1]].
    """
    order = np.argsort(rows, kind="stable")
    start = np.zeros(n_rows + 1, dtype=np.int64)
    start[1:] = np.cumsum(np.bincount(rows, minlength=n_rows))
    return start, cols[order].astype(np.int32), values[order]


def split_random(mask, test_fraction, seed):
    """True for a random test_fraction of the ratings in mask."""
    generator = random.Random(seed)
    rows = np.where(mask)[0]
    is_test = np.zeros(len(mask), dtype=bool)
    is_test[rows] = [generator.random() <= test_fraction for _ in rows]
    return is_test


def split_last(data, mask, test_fraction):
    """True for the last test_fraction (in time) of each user's ratings in mask."""
    rows = np.where(mask)[0]
    rows = rows[np.lexsort((data.times[rows], data.users[rows]))]  # by user, then time
    count = np.bincount(data.users[rows], minlength=data.n_users)
    first = np.cumsum(count) - count
    users = data.users[rows]
    position = np.arange(len(rows)) - first[users]  # 0, 1, 2, ... inside each user
    n_test = np.maximum(1, np.round(test_fraction * count))
    is_last = np.zeros(len(mask), dtype=bool)
    is_last[rows] = position >= (count - n_test)[users]
    return is_last
