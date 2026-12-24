# movielens-recommender

MovieLens recommender system with user and movie biases and trait vectors, trained by Alternating Least Squares (ALS) and scaled to 32M ratings with Numba. AIMS South Africa, Applied Machine Learning at Scale project.

## Results

Test RMSE on MovieLens 32M (test set = last 20% of each user's ratings in time):

| Model | Test RMSE | R² |
|---|---|---|
| Mean rating | 1.0584 | -0.006 |
| Biases only | 0.8719 | 0.317 |
| Biases + trait vectors (k = 16) | 0.8093 | 0.412 |
| Biases + trait vectors + genres (k = 16) | 0.8073 | 0.415 |

## Repository

| Path | Content |
|---|---|
| `notebooks/Practical_1_2_3_4.ipynb` | Data analysis, biases, trait vectors, scaling to 32M, dummy user, polarizing movies |
| `notebooks/Practical_5.ipynb` | Genre vectors: derivation, results, cold start, 2D map |
| `notebooks/Checks_small.ipynb` | The package gives the same numbers as the notebook; choice of k on the validation set |
| `movielens/data.py` | Load the ratings, index them by user and by movie, train / validation / test splits |
| `movielens/als.py` | ALS updates, loss, RMSE, training loop |
| `movielens/genres.py` | ALS with genre trait vectors |
| `movielens/recommend.py` | Recommendations for a new ("dummy") user |
| `movielens/plots.py` | Figures (saved as pdf and svg in `figures/`) |
| `tests/` | Tests: the loss goes down, the gradient is zero after an update, the splits are correct |

## How to run

```bash
git clone https://github.com/YunoGr/movielens-recommender
cd movielens-recommender
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

Then open the folder in VS Code, choose the `.venv` kernel and run a notebook. The notebooks also run on Google Colab.

The data is downloaded from Kaggle the first time, with `kagglehub`. To use a copy that you already have, put it in `data/ml-32m/` or `data/ml-latest-small/` (this folder is not committed).

## Data

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
