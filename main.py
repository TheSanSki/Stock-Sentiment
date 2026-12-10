"""Command-line entry point: python main.py TSLA"""

import argparse

from dotenv import load_dotenv

from data_collection import get_news_data, get_stock_data
from ml_model import prepare_data, train_and_evaluate
from sentiment_analysis import analyze_sentiment
from visualization import plot_sentiment_vs_price


def main(ticker):
    print(f"--- Starting analysis for {ticker} ---")

    print("\n1. Fetching stock data...")
    stock_data = get_stock_data(ticker, period="6mo")
    print(f"Fetched {len(stock_data)} trading days.")

    print("\n2. Fetching news data...")
    news_data = get_news_data(ticker, days_back=30)
    print(f"Fetched {len(news_data)} headlines.")

    print("\n3. Scoring sentiment...")
    _, daily_sentiment = analyze_sentiment(news_data)
    print(daily_sentiment.tail() if not daily_sentiment.empty else "No sentiment data.")

    print("\n4. Building features...")
    merged = prepare_data(stock_data, daily_sentiment)
    if merged.empty:
        print("No overlapping price and news days, stopping.")
        return
    print(f"{len(merged)} trading days have both prices and headlines.")

    print("\n5. Plotting...")
    plot_sentiment_vs_price(merged)

    print("\n6. Training and evaluating...")
    train_and_evaluate(merged)

    print("\n--- Done ---")


if __name__ == "__main__":
    load_dotenv()  # picks up NEWS_API_KEY from a local .env file if present
    parser = argparse.ArgumentParser(description="Stock market sentiment analyzer")
    parser.add_argument("ticker", nargs="?", default="AAPL", help="Ticker symbol, e.g. AAPL")
    main(parser.parse_args().ticker.upper())
