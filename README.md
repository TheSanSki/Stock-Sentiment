# Stock Sentiment Analyzer

[![CI](https://github.com/TheSanSki/Stock-Sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/TheSanSki/Stock-Sentiment/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Does today's news sentiment help predict whether a stock closes higher tomorrow? This project pulls recent headlines and daily prices, scores the headlines with NLP, and tests that question against a naive baseline, with a Streamlit dashboard and a CLI.

<!-- TODO(Sanjay): add a screenshot of the Streamlit app, e.g. docs/screenshot.png -->
<!-- ![Dashboard screenshot](docs/screenshot.png) -->

## How it works

```
yfinance (daily prices) ─┐
                         ├─► join on trading day ─► features ─► chronological split ─► baseline / LogReg / Random Forest
NewsAPI (headlines) ─► VADER sentiment ─► daily mean ─┘
```

1. **Collect** six months of daily prices (yfinance) and the last ~30 days of headlines mentioning the ticker (NewsAPI).
2. **Score** each headline with VADER's compound score (−1 to 1) and average per day.
3. **Build features** on the full trading calendar: today's sentiment and today's price change. **Target:** does tomorrow close above today?
4. **Evaluate** on a chronological train/test split against a majority-class baseline, so the model is never tested on days earlier than it trained on.

The reasoning behind each choice is in [docs/DESIGN.md](docs/DESIGN.md).

## Results

<!-- TODO(Sanjay): run `python main.py AAPL` (with a NewsAPI key) for a few tickers and paste the real output here. Don't round up. -->

| Ticker | Days | Majority baseline | Logistic Regression | Random Forest |
|---|---|---|---|---|
| _fill in_ | | | | |

**Honest caveat:** NewsAPI's free tier gives ~20 trading days of overlap, so the test set is only ~4 days. Accuracy on that is anecdotal. The pipeline is the point of this project; a longer news archive is the next step (see [limitations](docs/DESIGN.md#known-limitations-and-next-steps)).

## Run it

Requires Python 3.10+.

```bash
git clone https://github.com/TheSanSki/Stock-Sentiment.git
cd Stock-Sentiment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # optional: add your free key from https://newsapi.org
```

Without a key the app runs on placeholder headlines (and tells you so).

```bash
streamlit run app.py        # dashboard at http://localhost:8501
python main.py TSLA         # CLI: prints metrics and saves sentiment_vs_price.png
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use synthetic data and make no network calls. They check the feature alignment (price change and target use the previous and next *trading* day), the chronological split, and that the last trading day is held out for the live prediction.

## Project structure

```
app.py                 Streamlit dashboard
main.py                CLI entry point
data_collection.py     yfinance + NewsAPI clients (with offline fallback)
sentiment_analysis.py  VADER scoring and daily aggregation
ml_model.py            features, chronological split, models
visualization.py       price vs. sentiment chart
tests/                 pytest suite
docs/DESIGN.md         design decisions and limitations
```

## Tech

Python, pandas, scikit-learn, NLTK (VADER), yfinance, NewsAPI, matplotlib/seaborn, Streamlit, pytest, GitHub Actions.

---

Educational project, not financial advice. MIT licensed.
