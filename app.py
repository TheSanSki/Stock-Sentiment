"""Streamlit dashboard: streamlit run app.py"""

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from data_collection import get_news_data, get_stock_data
from ml_model import FEATURES, latest_features, prepare_data, train_and_evaluate
from sentiment_analysis import analyze_sentiment
from visualization import make_sentiment_price_figure

load_dotenv()

st.set_page_config(page_title="Stock Sentiment Analyzer", page_icon="📈", layout="wide")

st.title("📈 Stock Market Sentiment Analyzer")
st.markdown(
    "Scores recent news headlines with VADER, joins them with daily prices, and tests whether "
    "sentiment plus today's price change can predict **tomorrow's direction** better than a naive baseline."
)

with st.sidebar:
    st.header("⚙️ Configuration")
    ticker = st.text_input("Stock ticker", value="AAPL").strip().upper()
    api_key = st.text_input("NewsAPI key (optional)", type="password", help="Without a key the app uses placeholder headlines.")
    run = st.button("Run analysis", type="primary")

if run:
    with st.spinner(f"Fetching data and running analysis for {ticker}..."):
        stock_data = get_stock_data(ticker, period="6mo")
        news_data = get_news_data(ticker, api_key=api_key or None, days_back=30)
        _, daily_sentiment = analyze_sentiment(news_data)
        merged = prepare_data(stock_data, daily_sentiment)

    if news_data.attrs.get("is_mock"):
        st.warning("No NewsAPI key provided, so placeholder headlines are used. Charts and model scores are for demo only.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📰 Recent headlines")
        if news_data.empty:
            st.info("No headlines found.")
        else:
            st.dataframe(news_data[["Date", "Headline", "Source"]].head(10), use_container_width=True)
    with col2:
        st.subheader("🧠 Daily sentiment")
        if daily_sentiment.empty:
            st.info("No sentiment data.")
        else:
            st.dataframe(daily_sentiment.tail(10), use_container_width=True)

    st.divider()
    if merged.empty:
        st.error("No days have both prices and headlines, so there is nothing to model.")
        st.stop()

    st.subheader("📊 Price vs. sentiment")
    st.pyplot(make_sentiment_price_figure(merged, style="darkgrid", figsize=(10, 4)))

    st.divider()
    st.subheader("🤖 Next-day direction models")
    models, metrics = train_and_evaluate(merged, verbose=False)
    if models is None:
        st.info("Too few overlapping days to train and test a model.")
        st.stop()

    n_test = max(1, int(round(len(merged) * 0.2)))
    st.caption(f"Chronological split: trained on the first {len(merged) - n_test} days, tested on the last {n_test}.")
    st.dataframe(
        pd.DataFrame({"Model": list(metrics), "Test accuracy": [f"{v:.0%}" for v in metrics.values()]}),
        hide_index=True,
    )
    if n_test < 30:
        st.caption("The test set is small, so treat these accuracies as rough.")

    latest = latest_features(stock_data, daily_sentiment)
    if latest is None:
        st.info("The latest trading day has no headlines, so there is no next-session prediction.")
    else:
        st.markdown(f"**Prediction for the session after {latest['Date'].iloc[0]:%Y-%m-%d}**")
        label = {1: "📈 Up", 0: "📉 Down"}
        cols = st.columns(len(models))
        for col, (name, model) in zip(cols, models.items()):
            col.metric(name, label[int(model.predict(latest[FEATURES])[0])])

    st.caption("Educational project, not financial advice.")
