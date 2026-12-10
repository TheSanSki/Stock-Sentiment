"""Headline sentiment scoring with NLTK's VADER lexicon."""

import nltk
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

try:
    nltk.data.find("sentiment/vader_lexicon")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

_analyzer = None


def _get_analyzer():
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return _analyzer


def score_headline(text):
    """VADER compound score in [-1, 1]; missing text counts as neutral."""
    if pd.isna(text):
        return 0.0
    return _get_analyzer().polarity_scores(str(text))["compound"]


def analyze_sentiment(news_df):
    """Score each headline and average the scores per calendar day.

    Returns ``(scored_news, daily_sentiment)``. The input frame is not modified.
    """
    if news_df.empty:
        return news_df, pd.DataFrame(columns=["Date", "Sentiment_Score"])

    scored = news_df.copy()
    scored["Sentiment_Score"] = scored["Headline"].apply(score_headline)
    daily = scored.groupby("Date", as_index=False)["Sentiment_Score"].mean()
    return scored, daily
