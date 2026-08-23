import yfinance as yf
import requests
import pandas as pd
import os
from datetime import datetime, timedelta

def get_stock_data(ticker, period="30d"):
    """
    Fetches historical stock data using yfinance.
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    df.reset_index(inplace=True)
    df['Date'] = pd.to_datetime(df['Date']).dt.date
    return df

def get_news_data(ticker, api_key=None, days_back=30):
    """
    Fetches news data using NewsAPI.
    If no API key is provided, returns mock data for demonstration.
    """
    if api_key is None:
        api_key = os.environ.get("NEWS_API_KEY")
    
    if not api_key:
        print("Warning: No NEWS_API_KEY found. Returning mock news data.")
        # Return mock data
        dates = [(datetime.now() - timedelta(days=i)).date() for i in range(days_back)]
        mock_news = []
        for d in dates:
            mock_news.append({"Date": d, "Headline": f"{ticker} announces new product on {d} causing excitement", "Source": "MockNews"})
            mock_news.append({"Date": d, "Headline": f"Market concerns over {ticker} supply chain on {d}", "Source": "MockNews"})
        return pd.DataFrame(mock_news)
        
    url = f"https://newsapi.org/v2/everything?q={ticker}&language=en&sortBy=publishedAt&apiKey={api_key}"
    response = requests.get(url)
    if response.status_code != 200:
        print(f"Error fetching news: {response.status_code} - {response.text}")
        return pd.DataFrame()
        
    articles = response.json().get('articles', [])
    
    news_list = []
    for article in articles:
        pub_date = datetime.strptime(article['publishedAt'], "%Y-%m-%dT%H:%M:%SZ").date()
        news_list.append({
            "Date": pub_date,
            "Headline": article['title'],
            "Source": article['source']['name']
        })
        
    return pd.DataFrame(news_list)
