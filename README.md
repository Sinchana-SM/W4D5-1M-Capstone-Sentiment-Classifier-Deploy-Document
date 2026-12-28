# W4D5 Capstone: Sentiment Classifier

Classifies movie reviews as positive or negative using TF-IDF features.
Data: NLTK movie_reviews (2,000 reviews, balanced), downloaded on first run.

## Run
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python train.py                 # reports, plots, MLflow runs, saved model
    uvicorn app:app --reload        # docs at http://127.0.0.1:8000/docs
    pytest -q
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## Deploy with Docker
    docker build -t sentiment .
    docker run -p 8000:8000 sentiment

## API
`GET /health`, and `POST /predict` with 1 to 100 texts:

    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
      -d '{"texts":["A wonderful, moving film.","Dull and far too long."]}'

## Results (400 held-out reviews)
| model | cv_f1 | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| logistic_regression | 0.878 | 0.870 | 0.859 | 0.885 | 0.872 | 0.953 |
| random_forest | 0.770 | 0.830 | 0.918 | 0.725 | 0.810 | 0.916 |

Logistic Regression was selected by 5-fold cross-validation F1. Random Forest had
higher precision, but missed many more positive reviews (lower recall).

![ROC curve](reports/roc_curve.png)
![Logistic Regression](reports/confusion_logistic_regression.png)
![Random Forest](reports/confusion_random_forest.png)

## Limitations
- Trained on movie reviews only, so it may do poorly on other kinds of text.
- English only, with no neutral class. Sarcasm and negation can mislead it.
