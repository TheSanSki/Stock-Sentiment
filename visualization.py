import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_sentiment_vs_price(df):
    """
    Plots the stock closing price and the sentiment score over time.
    """
    if df.empty:
        print("No data to plot.")
        return
        
    # Set the style
    sns.set_theme(style="whitegrid")
    
    # Create a figure and axis
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Plot Close Price on the primary y-axis
    color = 'tab:blue'
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Stock Close Price', color=color)
    ax1.plot(df['Date'], df['Close'], color=color, marker='o', label='Close Price')
    ax1.tick_params(axis='y', labelcolor=color)
    
    # Create a secondary y-axis for Sentiment Score
    ax2 = ax1.twinx()  
    color = 'tab:orange'
    ax2.set_ylabel('Sentiment Score', color=color)
    ax2.plot(df['Date'], df['Sentiment_Score'], color=color, marker='x', linestyle='--', label='Sentiment Score')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Title and layout
    plt.title('Stock Price vs. Daily News Sentiment')
    fig.tight_layout() 
    
    # Save the plot instead of just showing it so it works in headless environments
    plt.savefig('sentiment_vs_price.png')
    print("Graph saved as 'sentiment_vs_price.png'")
    
    # Also show it (this will open a window if a display is available)
    try:
        plt.show(block=False)
        plt.pause(3)
        plt.close()
    except Exception as e:
        print("Could not display graph interactively (expected in some terminals).")
