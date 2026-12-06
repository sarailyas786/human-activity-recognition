# Human Activity Recognition

Classifying human activities (walking, walking upstairs, walking downstairs, sitting, standing, laying) from smartphone accelerometer and gyroscope data.
Course: Big Data Analytics (CS-404), Group 16.

Team: Sara Ilyas (leader), Muhammad Abu Bakar, Quratulain Afzal.

## Dataset
UCI "Human Activity Recognition Using Smartphones" (10,299 windows, 561 features, 30 subjects).
1. Download the zip from https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
2. Unzip it and place the folder at `data/UCI_HAR_Dataset/` (it must contain `features.txt`, `activity_labels.txt`, `train/`, `test/`).
3. The `data/` folder is git-ignored; raw data is never committed.

## Setup
```bash
uv sync
```

## Usage
```bash
uv run python -m har train                  # train models
uv run streamlit run app/dashboard.py       # open the dashboard
uv run pytest                               # run tests
uv run ruff check . && uv run ruff format . # lint
```

## Pipeline
1. `src/har/data.py`: load the dataset
2. `src/har/preprocess.py`: clean, stratified subject-wise 70/15/15 split, scale
3. `src/har/features.py`: feature extraction
4. `src/har/models.py`: train and tune models (validation set)
5. `src/har/evaluate.py`: final evaluation (test set, used once)
6. `app/dashboard.py`: Streamlit dashboard

## Workflow
Branch from `main` as `feature/<name>`, use Conventional Commits, open a pull request, CI must pass.
