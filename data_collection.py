"""Data collection: daily prices from Yahoo Finance and headlines from NewsAPI."""

import os
from datetime import datetime, timedelta

import pandas as pd
import requests
import yfinance as yf

NEWSAPI_URL = "https://newsapi.org/v2/everything"


def get_stock_data(ticker, period="30d"):
    """Fetch daily OHLCV history for ``ticker`` with a plain ``Date`` column."""
    df = yf.Ticker(ticker).history(period=period)
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    return df


def make_mock_news(ticker, days_back=30):
    """Deterministic placeholder headlines so the pipeline runs without an API key.

    The sentiment of these headlines is identical every day, so any model
    trained on them learns nothing from sentiment. They exist only so the
    app can be demoed offline; results must not be interpreted.
    """
    today = datetime.now().date()
    rows = []
    for i in range(days_back):
        d = today - timedelta(days=i)
        rows.append({"Date": d, "Headline": f"{ticker} announces new product causing excitement", "Source": "MockNews"})
        rows.append({"Date": d, "Headline": f"Market concerns over {ticker} supply chain", "Source": "MockNews"})
    df = pd.DataFrame(rows)
    df.attrs["is_mock"] = True
    return df


def get_news_data(ticker, api_key=None, days_back=30):
    """Fetch recent English headlines mentioning ``ticker`` from NewsAPI.

    Falls back to :func:`make_mock_news` when no key is configured. The
    returned frame has ``attrs["is_mock"]`` set so callers can warn the user.
    Note: the NewsAPI free tier only returns roughly the last month of articles.
    """
    api_key = api_key or os.environ.get("NEWS_API_KEY")
    if not api_key:
        print("Warning: no NEWS_API_KEY found, using mock headlines (results are not meaningful).")
        return make_mock_news(ticker, days_back)

    params = {
        "q": ticker,
        "language": "en",
        "sortBy": "publishedAt",
        "from": (datetime.now() - timedelta(days=days_back)).date().isoformat(),
        "pageSize": 100,
    }
    # Send the key as a header so it never ends up in logged URLs.
    response = requests.get(NEWSAPI_URL, params=params, headers={"X-Api-Key": api_key}, timeout=15)
    if response.status_code != 200:
        print(f"Error fetching news: {response.status_code} - {response.text}")
        return pd.DataFrame(columns=["Date", "Headline", "Source"])

    news = [
        {
            # publishedAt is UTC; we bucket by UTC calendar date (see docs/DESIGN.md).
            "Date": datetime.strptime(a["publishedAt"], "%Y-%m-%dT%H:%M:%SZ").date(),
            "Headline": a["title"],
            "Source": a["source"]["name"],
        }
        for a in response.json().get("articles", [])
    ]
    df = pd.DataFrame(news, columns=["Date", "Headline", "Source"])
    df.attrs["is_mock"] = False
    return df
