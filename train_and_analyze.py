import matplotlib
matplotlib.use("Agg")
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import pandas as pd

df = pd.read_csv("cleaned_data.csv")
print(df.shape)
print(df.columns)
df.head()

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

X = df['cleaned_text'].fillna('')
y = df['airline_sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Training data:", X_train_tfidf.shape)
print("Testing data:", X_test_tfidf.shape)

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

nb = MultinomialNB()
lr = LogisticRegression(max_iter=1000)
blr = LogisticRegression(max_iter=1000, class_weight='balanced')

nb.fit(X_train_tfidf, y_train)
lr.fit(X_train_tfidf, y_train)
blr.fit(X_train_tfidf, y_train)

print("All three models trained successfully!")

nb_pred = nb.predict(X_test_tfidf)
lr_pred = lr.predict(X_test_tfidf)
blr_pred = blr.predict(X_test_tfidf)

print("Predictions completed!")

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

results = []

for name, pred in [
    ("Naive Bayes", nb_pred),
    ("Logistic Regression", lr_pred),
    ("Balanced Logistic Regression", blr_pred)
]:
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average='macro'),
        "Recall": recall_score(y_test, pred, average='macro'),
        "F1 Score": f1_score(y_test, pred, average='macro')
    })

results_df = pd.DataFrame(results)
results_df.round(4)

import matplotlib.pyplot as plt
import seaborn as sns

results_df.set_index('Model').plot(
    kind='bar', figsize=(10, 5)
)

plt.title("Sentiment Analysis - Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()

from sklearn.metrics import confusion_matrix

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

models = [
    ("Naive Bayes", nb_pred),
    ("Logistic Regression", lr_pred),
    ("Balanced Logistic Regression", blr_pred)
]

labels = ['negative', 'neutral', 'positive']

for ax, (name, pred) in zip(axes, models):
    cm = confusion_matrix(y_test, pred, labels=labels)

    sns.heatmap(cm, annot=True, fmt='d',
                cmap='Blues', ax=ax,
                xticklabels=labels,
                yticklabels=labels)

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=300)
plt.show()

best = results_df.loc[results_df['F1 Score'].idxmax()]

print("Best Performing Model:")
print(best)

results_df.to_csv("model_comparison.csv", index=False)

negative_df = df[df['airline_sentiment'] == 'negative'].copy()

negative_df = negative_df.dropna(subset=['cleaned_text'])

print("Total negative tweets:", len(negative_df))

from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer(
    max_features=5000,
    stop_words='english',
    min_df=5,
    max_df=0.9
)

negative_vectors = vectorizer.fit_transform(
    negative_df['cleaned_text']
)

print(negative_vectors.shape)

from sklearn.decomposition import LatentDirichletAllocation

lda = LatentDirichletAllocation(
    n_components=5,
    random_state=42,
    max_iter=20
)

lda.fit(negative_vectors)

print("LDA model trained successfully!")

words = vectorizer.get_feature_names_out()

for i, topic in enumerate(lda.components_):
    top_words = topic.argsort()[-10:][::-1]

    print("Topic", i + 1)
    print(", ".join(words[top_words]))
    print()

topic_distribution = lda.transform(negative_vectors)

negative_df['Topic'] = topic_distribution.argmax(axis=1) + 1

print(negative_df['Topic'].value_counts())

negative_df['Topic'].value_counts().sort_index().plot(
    kind='bar',
    color='steelblue',
    figsize=(8, 5)
)

plt.title("Customer Complaint Topic Distribution")
plt.xlabel("Topic")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("topic_distribution.png", dpi=300)
plt.show()

topic_names = {
    1: "Customer Service & Baggage",
    2: "Customer Support",
    3: "Flight Delays & Cancellations",
    4: "Waiting Time & Airport Delays",
    5: "Ticketing & Booking"
}

negative_df['Topic_Name'] = negative_df['Topic'].map(topic_names)

negative_df[['cleaned_text', 'Topic', 'Topic_Name']].head()

negative_df['Topic_Name'].value_counts().plot(
    kind='barh',
    figsize=(10, 5),
    color='teal'
)

plt.title("Major Customer Complaint Topics")
plt.xlabel("Number of Tweets")
plt.ylabel("Complaint Topic")
plt.tight_layout()
plt.savefig("complaint_topics.png", dpi=300)
plt.show()

airline_topics = pd.crosstab(
    negative_df['airline'],
    negative_df['Topic_Name']
)

airline_topics

plt.figure(figsize=(12, 6))

sns.heatmap(airline_topics, annot=True,
            fmt='d', cmap='YlOrRd')

plt.title("Airline-wise Customer Complaint Analysis")
plt.xlabel("Complaint Topic")
plt.ylabel("Airline")
plt.tight_layout()
plt.savefig("airline_complaint_heatmap.png", dpi=300)
plt.show()

negative_df.to_csv("topic_predictions.csv", index=False)

airline_topics.to_csv("airline_topic_distribution.csv")

print("Topic analysis results saved successfully!")

df['tweet_date'] = pd.to_datetime(df['tweet_date'])

print(df['tweet_date'].min())
print(df['tweet_date'].max())

daily_sentiment = pd.crosstab(
    df['tweet_date'],
    df['airline_sentiment']
)

daily_sentiment.plot(
    kind='line',
    figsize=(10, 5),
    marker='o',
    color=['red', 'gray', 'green']
)

plt.title("Daily Sentiment Trends")
plt.xlabel("Date")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("daily_sentiment_trends.png", dpi=300)
plt.show()

airline_sentiment = pd.crosstab(
    df['airline'],
    df['airline_sentiment'],
    normalize='index'
) * 100

airline_sentiment.plot(
    kind='bar',
    stacked=True,
    figsize=(10, 5),
    color=['red', 'gray', 'green']
)

plt.title("Airline-wise Sentiment Comparison")
plt.xlabel("Airline")
plt.ylabel("Percentage of Tweets")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("airline_sentiment.png", dpi=300)
plt.show()

negative_df.groupby('tweet_hour').size().plot(
    kind='line',
    marker='o',
    color='red',
    figsize=(10, 5)
)

plt.title("Hourly Customer Complaint Trends (UTC)")
plt.xlabel("Hour of the Day")
plt.ylabel("Number of Negative Tweets")
plt.xticks(range(24))
plt.grid(True)
plt.tight_layout()
plt.savefig("hourly_complaints.png", dpi=300)
plt.show()

print("Total tweets:", len(df))

print("\nOverall sentiment percentage:")
print(df['airline_sentiment'].value_counts(normalize=True) * 100)

print("\nAirline with highest negative sentiment percentage:")
print(airline_sentiment['negative'].idxmax())

print("\nAirline with highest positive sentiment percentage:")
print(airline_sentiment['positive'].idxmax())

print("\nMost common complaint topic:")
print(negative_df['Topic_Name'].value_counts().idxmax())

print("\nPeak complaint hour (UTC):")
print(negative_df['tweet_hour'].value_counts().idxmax())

print("\nDate with most negative tweets:")
print(daily_sentiment['negative'].idxmax())

daily_sentiment.to_csv("daily_sentiment.csv")
airline_sentiment.to_csv("airline_sentiment_percentage.csv")

print("Trend analysis completed successfully!")

import joblib

trained_models = {
    "Naive Bayes": nb,
    "Logistic Regression": lr,
    "Balanced Logistic Regression": blr
}

best_model = trained_models[best['Model']]

joblib.dump(best_model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")

import sklearn
import joblib
import pandas
import numpy

with open("requirements.txt", "w") as f:
    f.write(f"""streamlit
plotly
scikit-learn=={sklearn.__version__}
joblib=={joblib.__version__}
pandas=={pandas.__version__}
numpy=={numpy.__version__}
matplotlib
seaborn
""")
