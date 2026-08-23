import argparse
from data_collection import get_stock_data, get_news_data
from sentiment_analysis import analyze_sentiment
from ml_model import prepare_data, train_and_evaluate
from visualization import plot_sentiment_vs_price

def main(ticker):
    print(f"--- Starting Analysis for {ticker} ---")
    
    print("\n1. Fetching Stock Data...")
    stock_data = get_stock_data(ticker, period="6mo")
    print(f"Fetched {len(stock_data)} days of stock history.")
    
    print("\n2. Fetching News Data...")
    news_data = get_news_data(ticker, days_back=30)
    print(f"Fetched {len(news_data)} news articles.")
    
    print("\n3. Analyzing Sentiment...")
    news_with_scores, daily_sentiment = analyze_sentiment(news_data)
    if not daily_sentiment.empty:
        print("Recent Sentiment:")
        print(daily_sentiment.tail())
    else:
        print("No sentiment data to display.")
        
    print("\n4. Preparing Data for ML...")
    merged_data = prepare_data(stock_data, daily_sentiment)
    if merged_data.empty:
        print("Not enough overlapping data to train the model.")
        return
        
    print(f"Prepared {len(merged_data)} days of overlapping data.")
    
    print("\n5. Generating Visualization...")
    plot_sentiment_vs_price(merged_data)
    
    print("\n6. Training and Evaluating Models...")
    train_and_evaluate(merged_data)
    
    print("\n--- Analysis Complete ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock Market Sentiment Analyzer")
    parser.add_argument("ticker", type=str, nargs="?", default="AAPL", help="Stock ticker symbol (e.g., AAPL)")
    args = parser.parse_args()
    
    main(args.ticker)
