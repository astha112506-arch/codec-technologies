import pandas as pd
from textblob import TextBlob

tweets = [
    "I love this product",
    "This service is very bad",
    "The movie was okay",
    "Amazing experience",
    "Worst purchase ever"
]

df = pd.DataFrame(tweets, columns=["Tweet"])

def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["Tweet"].apply(get_sentiment)

print(df)