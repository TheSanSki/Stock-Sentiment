"""Feature engineering and next-day direction models.

Task: given today's average headline sentiment and today's price change,
predict whether tomorrow's close is higher than today's close.
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

FEATURES = ["Sentiment_Score", "Price_Change"]
MIN_ROWS = 10


def prepare_data(stock_df, sentiment_df):
    """Join prices with daily sentiment and build the target.

    Price features and the target are computed on the *full* trading
    calendar before the join, so ``Price_Change`` is always the change from
    the previous trading day and ``Target`` always compares with the next
    trading day, even on days that are later dropped for having no news.
    Inputs are not modified.
    """
    prices = stock_df.copy()
    prices["Date"] = pd.to_datetime(prices["Date"])
    prices = prices.sort_values("Date").reset_index(drop=True)

    prices["Price_Change"] = prices["Close"].diff()
    prices["Next_Day_Close"] = prices["Close"].shift(-1)
    prices["Target"] = (prices["Next_Day_Close"] > prices["Close"]).astype(int)
    # The first row has no previous close and the last row has no next close.
    prices = prices.dropna(subset=["Price_Change", "Next_Day_Close"])

    if sentiment_df is None or sentiment_df.empty:
        return prices.iloc[0:0].assign(Sentiment_Score=pd.Series(dtype=float))

    sentiment = sentiment_df.copy()
    sentiment["Date"] = pd.to_datetime(sentiment["Date"])

    # Inner join: only days with at least one headline are kept.
    merged = prices.merge(sentiment, on="Date", how="inner")
    return merged.sort_values("Date").reset_index(drop=True)


def latest_features(stock_df, sentiment_df):
    """Features for the most recent trading day, whose outcome is not known yet.

    ``prepare_data`` drops that day because it has no next close, so it can't
    be used for a "tomorrow" prediction. Returns ``None`` if the latest
    trading day has no headlines.
    """
    prices = stock_df.copy()
    prices["Date"] = pd.to_datetime(prices["Date"])
    prices = prices.sort_values("Date")
    prices["Price_Change"] = prices["Close"].diff()
    last = prices.iloc[[-1]]

    sentiment = sentiment_df.copy()
    sentiment["Date"] = pd.to_datetime(sentiment["Date"])
    row = last.merge(sentiment, on="Date", how="inner")
    if row.empty or row["Price_Change"].isna().any():
        return None
    return row[["Date", *FEATURES]]


def chronological_split(df, test_size=0.2):
    """Split by time (no shuffling) so the test set is strictly in the future."""
    n_test = max(1, int(round(len(df) * test_size)))
    return df.iloc[:-n_test], df.iloc[-n_test:]


def train_and_evaluate(df, test_size=0.2, verbose=True):
    """Train a baseline and two classifiers on a chronological split.

    Returns ``(models, metrics)`` where ``models`` maps name to fitted
    estimator and ``metrics`` maps name to test accuracy. Returns
    ``(None, None)`` when there is too little data to say anything.
    """
    if df is None or len(df) < MIN_ROWS:
        if verbose:
            print(f"Not enough data to train (need at least {MIN_ROWS} rows).")
        return None, None

    train, test = chronological_split(df, test_size)
    X_train, y_train = train[FEATURES], train["Target"]
    X_test, y_test = test[FEATURES], test["Target"]

    models = {
        # Always predicts the most common class in the training period.
        # A real model has to beat this to be worth anything.
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics[name] = accuracy_score(y_test, model.predict(X_test))

    if verbose:
        print(f"Train rows: {len(train)}, test rows: {len(test)} (chronological split)")
        for name, acc in metrics.items():
            print(f"{name:<20} accuracy: {acc:.2f}")
        if len(test) < 30:
            print("Note: the test set is very small, so these accuracies have high variance.")

    return models, metrics
