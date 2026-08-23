import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

def prepare_data(stock_df, sentiment_df):
    """
    Merges stock data and sentiment data.
    Creates target variable: 1 if price went up next day, else 0.
    """
    # Ensure Date columns are datetime objects for merging
    stock_df['Date'] = pd.to_datetime(stock_df['Date'])
    sentiment_df['Date'] = pd.to_datetime(sentiment_df['Date'])
    
    merged_df = pd.merge(stock_df, sentiment_df, on='Date', how='inner')
    
    if merged_df.empty:
        return merged_df
        
    # Calculate price change
    merged_df['Price_Change'] = merged_df['Close'].diff()
    
    # Target variable: Did the price go up the *next* day?
    # We shift the close price backwards by 1 to represent the next day's close
    merged_df['Next_Day_Close'] = merged_df['Close'].shift(-1)
    merged_df['Target'] = (merged_df['Next_Day_Close'] > merged_df['Close']).astype(int)
    
    # Drop the last row because it doesn't have a Next_Day_Close
    merged_df.dropna(inplace=True)
    
    return merged_df

def train_and_evaluate(df):
    """
    Trains models and returns evaluation metrics.
    """
    if df.empty or len(df) < 5:
        print("Not enough data to train model.")
        return None, None
        
    # Features: Sentiment Score and Previous Price Change
    X = df[['Sentiment_Score', 'Price_Change']]
    y = df['Target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Logistic Regression
    lr_model = LogisticRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_preds)
    
    # Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_preds)
    
    print("--- Logistic Regression ---")
    print(f"Accuracy: {lr_acc:.2f}")
    
    print("\n--- Random Forest ---")
    print(f"Accuracy: {rf_acc:.2f}")
    
    return lr_model, rf_model
