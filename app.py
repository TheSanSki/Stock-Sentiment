import streamlit as st
import pandas as pd
from data_collection import get_stock_data, get_news_data
from sentiment_analysis import analyze_sentiment
from ml_model import prepare_data, train_and_evaluate
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration for a premium look
st.set_page_config(
    page_title="Stock Sentiment Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for some minor styling tweaks
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    h1, h2, h3 {
        color: #f0f2f6;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 10px 24px;
        transition: all 0.3s ease 0s;
    }
    .stButton>button:hover {
        background-color: #ff6b6b;
        box-shadow: 0px 15px 20px rgba(255, 75, 75, 0.4);
        transform: translateY(-7px);
    }
    </style>
    """, unsafe_allow_html=True)

st.title("📈 Stock Market Sentiment Analyzer")
st.markdown("""
Welcome to the AI-powered stock sentiment dashboard. 
This tool aggregates the latest news, runs NLP sentiment analysis, and uses Machine Learning to predict short-term price movements.
""")

# Sidebar for inputs
with st.sidebar:
    st.header("⚙️ Configuration")
    ticker = st.text_input("Stock Ticker", value="AAPL").upper()
    api_key = st.text_input("NewsAPI Key (Optional)", type="password")
    analyze_button = st.button("Run Analysis")

if analyze_button:
    with st.spinner(f'Fetching data and running analysis for {ticker}...'):
        
        # 1. Fetch Data
        stock_data = get_stock_data(ticker, period="6mo")
        news_data = get_news_data(ticker, api_key=api_key if api_key else None, days_back=30)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📰 Recent News")
            if not news_data.empty:
                st.dataframe(news_data[['Date', 'Headline', 'Source']].head(10), use_container_width=True)
            else:
                st.warning("No news data found.")
                
        # 2. Analyze Sentiment
        news_with_scores, daily_sentiment = analyze_sentiment(news_data)
        
        with col2:
            st.subheader("🧠 Sentiment Scores")
            if not daily_sentiment.empty:
                st.dataframe(daily_sentiment.tail(10), use_container_width=True)
            else:
                st.warning("No sentiment data available.")

        # 3. Prepare ML Data
        st.divider()
        st.subheader("📊 Price vs Sentiment Visualization")
        merged_data = prepare_data(stock_data, daily_sentiment)
        
        if not merged_data.empty:
            # Generate the plot
            sns.set_theme(style="darkgrid")
            fig, ax1 = plt.subplots(figsize=(10, 4))
            
            color = 'tab:blue'
            ax1.set_xlabel('Date')
            ax1.set_ylabel('Close Price', color=color)
            ax1.plot(merged_data['Date'], merged_data['Close'], color=color, marker='o')
            ax1.tick_params(axis='y', labelcolor=color)
            
            ax2 = ax1.twinx()  
            color = 'tab:orange'
            ax2.set_ylabel('Sentiment Score', color=color)
            ax2.plot(merged_data['Date'], merged_data['Sentiment_Score'], color=color, marker='x', linestyle='--')
            ax2.tick_params(axis='y', labelcolor=color)
            
            fig.tight_layout() 
            st.pyplot(fig)
            
            # 4. ML Models
            st.divider()
            st.subheader("🤖 Machine Learning Predictions")
            st.markdown("Predicting if the stock will close **higher** the next day based on today's sentiment and price change.")
            
            lr_model, rf_model = train_and_evaluate(merged_data)
            
            if lr_model and rf_model:
                # We can do a dummy evaluation display here since train_and_evaluate prints to console
                # To make it UI friendly, let's just grab the latest day's data and predict
                latest_data = merged_data.iloc[-1:]
                features = latest_data[['Sentiment_Score', 'Price_Change']]
                
                lr_pred = lr_model.predict(features)[0]
                rf_pred = rf_model.predict(features)[0]
                
                pred_mapping = {1: "📈 UP", 0: "📉 DOWN"}
                
                m1, m2 = st.columns(2)
                m1.metric(label="Logistic Regression Prediction (Tomorrow)", value=pred_mapping[lr_pred])
                m2.metric(label="Random Forest Prediction (Tomorrow)", value=pred_mapping[rf_pred])
                
        else:
            st.error("Not enough overlapping data to visualize or train models.")
