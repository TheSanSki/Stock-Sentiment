# Design decisions

Why the project is built the way it is, and what I would change next.

## Data sources

- **yfinance** for daily prices: free, no key, returns pandas DataFrames directly.
- **NewsAPI** for headlines: keyword search by ticker, sorted by publish date, free tier is enough for a proof of concept.
  - The free tier only returns about the last 30 days, which caps the dataset at roughly 20 trading days. This is the project's biggest limitation (see below).
  - Without a key the app falls back to placeholder headlines with constant sentiment so it can still be demoed. Results on placeholder data mean nothing and the UI says so.

## Sentiment: VADER instead of a transformer

VADER is a lexicon and rule-based scorer tuned for short social and news text (it handles capitalisation, punctuation and negation). It needs no training data and no GPU, which suits a small project. Its weakness is domain language: words like "short", "beat" or "guidance" carry financial meaning VADER doesn't know. A finance-tuned transformer such as FinBERT is the natural upgrade.

## Features and target

- **Target:** 1 if tomorrow's close is above today's close, else 0.
- **Features:** today's mean headline sentiment and today's price change.
- Price change and target are computed on the full trading calendar *before* joining with news, so a day's change is always relative to the previous trading day, even if that day had no news.

## Evaluation

- **Chronological split.** The last 20% of days are the test set. A random split would let the model train on days after the ones it is tested on, which leaks future information in a time series.
- **Majority-class baseline.** Next-day direction is close to a coin flip, so accuracy alone is misleading. A model is only interesting if it beats always predicting the most common class.
- **Small test set.** With ~20 usable days the test set is ~4 days, so accuracy moves in steps of 25%. Treat any number as anecdotal until the data window is longer.

## Models

- **Logistic Regression:** interpretable linear baseline, hard to overfit.
- **Random Forest:** captures non-linear interactions, needs little tuning. With two features and ~16 training rows it will overfit easily.

## Missing news days

Days without headlines are dropped (inner join). Alternatives: treat them as neutral (0.0) or forward-fill the last score. Dropping is the most conservative choice because it doesn't invent signal.

## Known limitations and next steps

1. **More history.** Use a news source with an archive (for example GDELT) to get hundreds of labelled days, then use walk-forward cross-validation (`sklearn.model_selection.TimeSeriesSplit`).
2. **Timing.** Headlines are bucketed by UTC publish date. News published after the 4 pm ET close should count toward the next trading day.
3. **Query quality.** Searching by ticker ("AAPL") misses articles that only use the company name and catches unrelated matches.
4. **Better sentiment.** Compare VADER against FinBERT on a labelled financial headline set.
