
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from text_cleaning import clean_tweet
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)

st.set_page_config(
    page_title="Airline Sentiment Intelligence",
    page_icon="✈️",
    layout="wide"
)

df = pd.read_csv("cleaned_data.csv")
topics = pd.read_csv("topic_predictions.csv")
results = pd.read_csv("model_comparison.csv")

df['tweet_date'] = pd.to_datetime(df['tweet_date'])
topics['tweet_date'] = pd.to_datetime(topics['tweet_date'])

st.title("✈️ Airline Sentiment Intelligence")
st.caption("Social Media Trend and Knowledge Discovery System")

colors = {
    'positive': '#22c55e',
    'negative': '#ef4444',
    'neutral': '#94a3b8'
}

# Sidebar filters

st.sidebar.header("Dashboard Filters")

airlines = st.sidebar.multiselect(
    "Select Airlines",
    sorted(df['airline'].unique()),
    default=sorted(df['airline'].unique())
)

sentiments = st.sidebar.multiselect(
    "Select Sentiments",
    ['positive', 'negative', 'neutral'],
    default=['positive', 'negative', 'neutral']
)

dates = st.sidebar.date_input(
    "Select Date Range",
    (df['tweet_date'].min().date(),
     df['tweet_date'].max().date())
)

if len(dates) != 2:
    st.warning("Select a start and end date.")
    st.stop()

filtered = df[
    df['airline'].isin(airlines) &
    df['airline_sentiment'].isin(sentiments) &
    (df['tweet_date'].dt.date >= dates[0]) &
    (df['tweet_date'].dt.date <= dates[1])
]

filtered_topics = topics[
    topics['tweet_id'].isin(filtered['tweet_id'])
]

# Dashboard tabs

tab1, tab2, tab3, tab4 = st.tabs([
    "Sentiment Overview",
    "Complaint Analysis",
    "Model Performance",
    "Live Prediction"
])

with tab1:

    total = len(filtered)

    positive = len(filtered[
        filtered['airline_sentiment'] == 'positive'
    ])

    negative = len(filtered[
        filtered['airline_sentiment'] == 'negative'
    ])

    neutral = len(filtered[
        filtered['airline_sentiment'] == 'neutral'
    ])

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Tweets", total)
    c2.metric("Positive Tweets", positive)
    c3.metric("Negative Tweets", negative)
    c4.metric("Neutral Tweets", neutral)

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            filtered,
            names='airline_sentiment',
            hole=0.5,
            title="Overall Sentiment Distribution",
            color='airline_sentiment',
            color_discrete_map=colors
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        airline_counts = filtered.groupby(
            ['airline', 'airline_sentiment']
        ).size().reset_index(name='Count')

        fig = px.bar(
            airline_counts,
            x='airline',
            y='Count',
            color='airline_sentiment',
            title="Airline-wise Sentiment",
            color_discrete_map=colors
        )

        st.plotly_chart(fig, use_container_width=True)

    daily = filtered.groupby(
        ['tweet_date', 'airline_sentiment']
    ).size().reset_index(name='Count')

    fig = px.line(
        daily,
        x='tweet_date',
        y='Count',
        color='airline_sentiment',
        markers=True,
        title="Daily Sentiment Trends",
        color_discrete_map=colors
    )

    st.plotly_chart(fig, use_container_width=True)


with tab2:

    st.header("Customer Complaint Discovery")

    if filtered_topics.empty:

        st.info("No complaint topics for the selected filters.")

    else:

        complaint_counts = filtered_topics[
            'Topic_Name'
        ].value_counts().reset_index()

        complaint_counts.columns = ['Topic', 'Count']

        fig = px.bar(
            complaint_counts,
            x='Count',
            y='Topic',
            orientation='h',
            title="Major Customer Complaint Topics",
            color='Count',
            color_continuous_scale='Blues'
        )

        st.plotly_chart(fig, use_container_width=True)

        heatmap = pd.crosstab(
            filtered_topics['airline'],
            filtered_topics['Topic_Name']
        )

        fig = px.imshow(
            heatmap,
            text_auto=True,
            color_continuous_scale='YlOrRd',
            title="Airline-wise Complaint Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

        hourly = filtered_topics.groupby(
            'tweet_hour'
        ).size().reset_index(name='Count')

        fig = px.line(
            hourly,
            x='tweet_hour',
            y='Count',
            markers=True,
            title="Hourly Complaint Trends (UTC)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Decision-Making Insights")

        st.success(
            "Most common discovered complaint topic: " +
            complaint_counts.iloc[0]['Topic']
        )

        st.write("""
        - Improve baggage tracking and customer service.
        - Reduce customer support waiting times.
        - Improve flight cancellation communication.
        - Optimize airport operations and booking systems.
        """)


with tab3:

    st.header("Data Mining Model Evaluation")
    st.caption("Exploratory held-out comparison; model selection on this split is not an independent final test.")

    st.dataframe(results, use_container_width=True)

    fig = px.bar(
        results,
        x='Model',
        y=['Accuracy', 'Precision', 'Recall', 'F1 Score'],
        barmode='group',
        title="Model Performance Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    best = results.loc[results['F1 Score'].idxmax()]

    st.success("Best model by macro F1-score: " + best['Model'])

    st.metric(
        "Macro F1 Score",
        f"{best['F1 Score']:.2%}"
    )


with tab4:

    st.header("Predict Sentiment of a New Tweet")

    model = joblib.load("sentiment_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")

    tweet = st.text_area("Enter a customer tweet")

    if st.button("Analyse Sentiment"):

        if tweet.strip():

            cleaned = [clean_tweet(tweet)]

            prediction = model.predict(
                tfidf.transform(cleaned)
            )[0]

            if prediction == 'positive':
                st.success("Positive Sentiment 😊")

            elif prediction == 'negative':
                st.error("Negative Sentiment 😞")

            else:
                st.info("Neutral Sentiment 😐")

        else:
            st.warning("Please enter a tweet.")

st.divider()

st.caption(
    "Knowledge Discovery in Databases | KDD AAT Project"
)