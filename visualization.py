"""Plot closing price against daily sentiment on twin y-axes."""

import matplotlib

matplotlib.use("Agg")  # headless backend: works in terminals, CI and Streamlit
import matplotlib.pyplot as plt
import seaborn as sns


def make_sentiment_price_figure(df, style="whitegrid", figsize=(12, 6)):
    """Return a matplotlib Figure with Close price (left) and sentiment (right)."""
    sns.set_theme(style=style)
    fig, ax1 = plt.subplots(figsize=figsize)

    ax1.set_xlabel("Date")
    ax1.set_ylabel("Close price", color="tab:blue")
    ax1.plot(df["Date"], df["Close"], color="tab:blue", marker="o", label="Close price")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Mean VADER compound score", color="tab:orange")
    ax2.plot(df["Date"], df["Sentiment_Score"], color="tab:orange", marker="x", linestyle="--", label="Sentiment")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    ax1.set_title("Stock price vs. daily news sentiment")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_sentiment_vs_price(df, path="sentiment_vs_price.png"):
    """Save the price/sentiment chart to ``path`` and return the path."""
    if df.empty:
        print("No data to plot.")
        return None
    fig = make_sentiment_price_figure(df)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Chart saved to {path}")
    return path
