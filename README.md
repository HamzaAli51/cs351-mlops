# MovieLens ML System: an End-to-End MLOps Pipeline

![CI](https://github.com/HamzaAli51/cs351-mlops/actions/workflows/ci.yml/badge.svg)

A complete machine learning system that predicts and recommends movies, built the way real teams ship ML: a web API, an automated training pipeline, automated tests, Docker containers and a CI/CD pipeline.

- **Domain:** Entertainment & Media (MovieLens dataset, about 100,000 ratings)
- **Course:** CS351 Artificial Intelligence, GIKI (Dr. Ali Imran Sandhu)

## What is inside

| Part | Tool | What it does |
|---|---|---|
| Prediction API | FastAPI | Predicts ratings, recommends movies, accepts CSV uploads |
| Training pipeline | Prefect | Ingest, validate, split, features, train, evaluate, quality gate, save (with retries and Discord alerts) |
| Automated testing | pytest + custom checks | Data integrity, drift detection, performance gate, 37 tests |
| Containers | Docker + Docker Compose | API, Prefect server, database and trainer in containers |
| CI/CD | GitHub Actions | Lint, tests, validation, training, image build and deployment on every push |
| ML tasks | scikit-learn, statsmodels, mlxtend | Classification, regression, recommendation, clustering, PCA/SVD, association rules, time series |

## Quick start

Pick **one** option. You need `git` for both. On Windows, run the commands in WSL or Git Bash.

### Option A: Docker (nothing to install except Docker)

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) first. The first build downloads a lot of packages, so it can take a while on a slow connection. Let it finish.

```bash
git clone https://github.com/HamzaAli51/cs351-mlops.git
cd cs351-mlops

docker compose build
docker compose run --rm trainer
docker compose up -d api
```

What each line does:

1. `build` builds the images.
2. `run --rm trainer` runs the training pipeline in a container and saves the model into the `models/` folder.
3. `up -d api` starts the API in the background.

Now open **http://localhost:8000/docs**. The Prefect dashboard (where you can see the training run) is at **http://localhost:4200**.

To stop everything: `docker compose down`

### Option B: Python on your computer

You need **Python 3.12** (the versions in `requirements.txt` were tested on it).

```bash
git clone https://github.com/HamzaAli51/cs351-mlops.git
cd cs351-mlops

python3 -m venv .venv            # optional, keeps packages tidy
source .venv/bin/activate        # Windows (not WSL): .venv\Scripts\activate

pip install -r requirements.txt
python3 -m src.pipelines.training_flow
uvicorn src.api.main:app
```

What each step does:

1. `pip install` installs the exact package versions.
2. `training_flow` downloads the data, trains the models and saves them in `models/`. It takes about a minute and ends with `✅ Training pipeline succeeded`.
3. `uvicorn` starts the API.

Now open **http://127.0.0.1:8000/docs**. Press `Ctrl+C` to stop the server.

> If you train a new model while the API is running, restart the API. It loads the model once when it starts.

## Using the API

The easiest way is the **/docs** page: click an endpoint, click **Try it out**, then **Execute**. You can also use `curl`:

| What you want | Request |
|---|---|
| Check it is alive | `GET /health` |
| See model version and test scores | `GET /model/info` |
| Predict one rating | `POST /predict/rating` with JSON |
| Predict from raw numbers | `POST /predict/features` with JSON |
| Predict many at once | `POST /predict/batch` with a CSV file |
| Get movie recommendations | `GET /recommend/{user_id}?n=10` |

**Predict a rating** (will user 1 like movie 318, Shawshank Redemption?):

```bash
curl -X POST http://localhost:8000/predict/rating \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "movie_id": 318}'
```

**Predict from numbers** (average ratings, rating counts and genres):

```bash
curl -X POST http://localhost:8000/predict/features \
  -H "Content-Type: application/json" \
  -d '{"user_mean": 4.2, "user_count": 100, "movie_mean": 4.4, "movie_count": 200, "genres": ["Drama", "Crime"]}'
```

**Top 5 recommendations for user 1:**

```bash
curl "http://localhost:8000/recommend/1?n=5"
```

**Upload a CSV** (it needs the columns `userId` and `movieId`):

```bash
printf 'userId,movieId\n1,318\n1,858\n2,1\n' > batch.csv
curl -X POST -F "file=@batch.csv" http://localhost:8000/predict/batch
```

Users and movies the model has never seen still get an answer (it falls back to the average rating).

## Other things you can run

Run these from the project folder (Option B setup):

| Command | What it does |
|---|---|
| `python3 -m pytest -q` | Runs all 37 automated tests |
| `python3 -m src.validation.run` | Runs the quality gate (data checks, drift, model scores) and writes `reports/validation_report.html` |
| `python3 -m src.models.train` | Trains and saves a model without Prefect |
| `python3 -m experiments.eda` | Explores the data and saves charts in `reports/figures/` |
| `python3 -m experiments.reg_clf_baselines` | Regression and classification experiments |
| `python3 -m experiments.recommender_experiment` | SVD recommender experiment |
| `python3 -m experiments.clustering_pca` | User clustering and PCA |
| `python3 -m experiments.association_rules` | "People who liked A also liked B" rules |
| `python3 -m experiments.timeseries` | Forecasts monthly rating volume |
| `python3 -m experiments.drift_demo` | Shows drift detection catching a fault |

Result tables are saved as CSV files in `reports/`.

## How the training pipeline works

```
ingest -> validate -> split -> features -> train -> evaluate -> quality gate -> save
```

- **Retries:** if the download fails, it retries after 5, 15 and 30 seconds.
- **Validation:** stops early if the data is broken (duplicates, missing values, ratings out of range).
- **Quality gate:** if the new model is worse than the limits (RMSE 0.90, AUC 0.75, SVD RMSE 0.95), it is **not saved**, so the last good model stays in use.
- **Versioning:** every model is saved in its own folder, `models/<timestamp>/`, with its scores. `models/latest.txt` points to the current one.
- **Alerts (optional):** a success or failure message goes to Discord.

### Discord alerts (optional)

Create a webhook in a Discord channel (Edit Channel, Integrations, Webhooks), then:

```bash
export DISCORD_WEBHOOK_URL="paste-your-webhook-url"
python3 -m src.pipelines.training_flow
```

For Docker, put `DISCORD_WEBHOOK_URL=...` in a file called `.env` next to `docker-compose.yml`. Never commit this file. Without a webhook, messages are just printed.

## Automatic checks on GitHub (CI/CD)

Every push runs `.github/workflows/ci.yml`:

1. **lint**: catches code errors.
2. **test**: runs the 37 tests.
3. **validate**: runs the quality gate and saves the report as a downloadable artifact.
4. **train**: trains the model with the Prefect pipeline (also runs every Monday and on demand).
5. **docker**: builds the API image and publishes it to GitHub Container Registry.
6. **deploy**: starts the published image with the new model and smoke-tests the endpoints.

If any step fails, the later steps are skipped, so a broken change never reaches deployment. You can also start it by hand from the **Actions** tab with **Run workflow**.

## Results

Scores on a held-out 20% test set:

| Task | Model | Result |
|---|---|---|
| Regression (rating) | Always predict the average | RMSE 1.0488 |
| | Linear regression | RMSE 0.8799 |
| | **Gradient boosting** | **RMSE 0.8620** |
| Classification (liked = rating 4+) | Logistic regression | Accuracy 0.7067, F1 0.6940, AUC 0.7787 |
| | **Gradient boosting** | **Accuracy 0.7157, F1 0.7085, AUC 0.7914** |
| Recommendation | Most popular movies | Precision@10 0.1225 |
| | SVD (20 factors) | Precision@10 0.1339 |
| Clustering | K-Means on user tastes | 3 groups (crime/thriller, action/sci-fi, comedy/romance) |
| Dimensionality reduction | PCA | 12 of 20 components keep 90% of the variance |
| Association rules | FP-Growth | 319 rules, strongest lift 4.16 (franchise sequels) |
| Time series | Monthly rating volume | Best RMSE: 12-month average (538.9); best MAE: Holt-Winters (371.1) |

## Project structure

```
src/
  data/          data download and feature engineering
  models/        recommender and training code
  api/           FastAPI app
  pipelines/     Prefect training flow and notifications
  validation/    data, drift and performance checks
tests/           automated tests
experiments/     one script per ML task
reports/         result tables, charts and validation report
models/          saved model versions (created by training)
.github/workflows/ci.yml   CI/CD pipeline
Dockerfile                 API image
Dockerfile.train           training and Prefect image
docker-compose.yml         API + Prefect server + Postgres + trainer
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError ... latest.txt` when starting the API | No model yet. Run the training step first |
| `No module named 'src'` | Run commands from the project folder, using `python3 -m ...` |
| `externally-managed-environment` when installing | Use the virtual environment steps in Option B |
| `permission denied` for Docker (Linux/WSL) | `sudo usermod -aG docker $USER`, then close and reopen the terminal |
| `port is already allocated` or address in use | Something else is using port 8000. Stop it (`docker compose down`) and retry |
| pip or Docker build times out | Slow network. Run the same command again; downloads are cached |
| A long `database is locked` error when Prefect starts | Harmless telemetry message. The pipeline still runs |

## Limitations

- The API loads the model only at startup, so it needs a restart to use a newly trained model.
- The dataset has no genuinely new data, so drift detection was tested on a split and an injected fault, not on live traffic.
- "Deployment" means a staging container on the CI runner, not a live server.

## Author

Hamza, GIKI (GitHub: [HamzaAli51](https://github.com/HamzaAli51)). Data: [MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens.
