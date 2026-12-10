"""Offline tests: synthetic prices and headlines, no network calls."""

import pandas as pd
import pytest

from ml_model import chronological_split, latest_features, prepare_data, train_and_evaluate
from sentiment_analysis import analyze_sentiment, score_headline


def make_prices(closes, start="2024-01-01"):
    dates = pd.bdate_range(start, periods=len(closes)).date
    return pd.DataFrame({"Date": dates, "Close": closes})


def test_vader_polarity_direction():
    assert score_headline("Company posts record profits, shares soar") > 0
    assert score_headline("Company faces fraud lawsuit, shares crash") < 0
    assert score_headline(None) == 0.0


def test_analyze_sentiment_averages_per_day_and_keeps_input():
    news = pd.DataFrame(
        {"Date": ["2024-01-01", "2024-01-01", "2024-01-02"], "Headline": ["great", "terrible", "great"]}
    )
    scored, daily = analyze_sentiment(news)
    assert "Sentiment_Score" not in news.columns  # input not mutated
    assert len(daily) == 2
    day1 = daily.loc[daily["Date"] == "2024-01-01", "Sentiment_Score"].iloc[0]
    assert day1 == pytest.approx(scored["Sentiment_Score"].iloc[:2].mean())


def test_price_change_and_target_use_full_trading_calendar():
    prices = make_prices([100, 101, 99, 105, 104])
    dates = prices["Date"].tolist()
    # Headlines only on day 0, 2 and 3: day 1 is missing.
    sentiment = pd.DataFrame({"Date": [dates[0], dates[2], dates[3]], "Sentiment_Score": [0.1, -0.2, 0.3]})

    merged = prepare_data(prices, sentiment)

    # Day 0 has no previous close, so only days 2 and 3 remain.
    assert merged["Date"].dt.date.tolist() == [dates[2], dates[3]]
    # Day 2 change is vs day 1 (101 -> 99), not vs the previous *news* day.
    assert merged["Price_Change"].tolist() == [-2, 6]
    # Day 2 target: 105 > 99 -> 1. Day 3 target: 104 > 105 -> 0.
    assert merged["Target"].tolist() == [1, 0]


def test_last_trading_day_is_excluded_from_training_but_used_for_prediction():
    prices = make_prices([100, 101, 102])
    dates = prices["Date"].tolist()
    sentiment = pd.DataFrame({"Date": dates, "Sentiment_Score": [0.0, 0.1, 0.2]})

    merged = prepare_data(prices, sentiment)
    assert dates[-1] not in merged["Date"].dt.date.tolist()

    latest = latest_features(prices, sentiment)
    assert latest["Date"].dt.date.iloc[0] == dates[-1]
    assert latest["Price_Change"].iloc[0] == 1


def test_chronological_split_puts_test_rows_after_train_rows():
    df = pd.DataFrame({"Date": pd.bdate_range("2024-01-01", periods=20)})
    train, test = chronological_split(df, test_size=0.25)
    assert len(test) == 5
    assert train["Date"].max() < test["Date"].min()


def test_train_and_evaluate_reports_baseline_and_models():
    n = 40
    closes = [100 + (i % 3) for i in range(n)]
    prices = make_prices(closes)
    sentiment = pd.DataFrame({"Date": prices["Date"], "Sentiment_Score": [((i * 7) % 5 - 2) / 2 for i in range(n)]})
    merged = prepare_data(prices, sentiment)

    models, metrics = train_and_evaluate(merged, verbose=False)
    assert set(metrics) == {"Majority baseline", "Logistic Regression", "Random Forest"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_train_and_evaluate_refuses_tiny_datasets():
    merged = prepare_data(make_prices([1, 2, 3]), pd.DataFrame({"Date": make_prices([1, 2, 3])["Date"], "Sentiment_Score": 0.0}))
    assert train_and_evaluate(merged, verbose=False) == (None, None)
