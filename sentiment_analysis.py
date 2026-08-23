import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download VADER lexicon if not already present
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

def analyze_sentiment(news_df):
    """
    Analyzes sentiment of news headlines using VADER.
    Returns the dataframe with an added 'Sentiment_Score' column and 
    a second dataframe with daily aggregated sentiment.
    """
    if news_df.empty:
        return news_df, pd.DataFrame()
        
    analyzer = SentimentIntensityAnalyzer()
    
    def get_compound_score(text):
        if pd.isna(text):
            return 0.0
        scores = analyzer.polarity_scores(str(text))
        return scores['compound']
        
    news_df['Sentiment_Score'] = news_df['Headline'].apply(get_compound_score)
    
    # Aggregate sentiment by date
    daily_sentiment = news_df.groupby('Date')['Sentiment_Score'].mean().reset_index()
    return news_df, daily_sentiment
