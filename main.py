from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np

# Load Netflix dataset
df = pd.read_csv("Dataset.csv")

# Display first 5 records
print("NETFLIX DATASET")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# STEP 11: DATA CLEANING AND PREPROCESSING

print("\n--- DATA PREPROCESSING ---")

# Select useful columns
features = ['type', 'director', 'country', 'rating', 'listed_in']

# Handle missing values and clean text
for column in features:
    df[column] = df[column].fillna("").astype(str).str.lower().str.strip()

# Combine content features into one column
df['content_features'] = df[features].agg(' '.join, axis=1)

# Display processed data
print("\nProcessed Dataset:")
print(df[['title', 'content_features']].head())

# Check processed dataset
print("\nMissing values after preprocessing:")
print(df['content_features'].isnull().sum())

print("\nData preprocessing completed successfully!")

# STEP 12: TF-IDF VECTORIZATION

print("\n--- TF-IDF VECTORIZATION ---")

# Create TF-IDF Vectorizer
tfidf = TfidfVectorizer(stop_words='english')

# Convert content features into numerical vectors
tfidf_matrix = tfidf.fit_transform(df['content_features'])

# Display results
print("\nTF-IDF Matrix Shape:")
print(tfidf_matrix.shape)

print("\nTotal Features Extracted:")
print(len(tfidf.get_feature_names_out()))

print("\nTF-IDF Vectorization Completed Successfully!")

# STEP 13: COSINE SIMILARITY

print("\n--- COSINE SIMILARITY ---")

# Select a Netflix title
selected_title = "Ganglands"

# Find the index of the selected title
title_index = df[df['title'].str.lower() == selected_title.lower()].index[0]

# Calculate similarity with all other titles
similarity_scores = cosine_similarity(
    tfidf_matrix[title_index],
    tfidf_matrix
).flatten()

# Exclude the selected title itself
similarity_scores[title_index] = -1

# Get the 5 most similar titles
similar_indices = similarity_scores.argsort()[::-1][:5]

# Display recommendations
print(f"\nTitles similar to: {selected_title}")

for index in similar_indices:
    print(
        df.iloc[index]['title'],
        "- Similarity Score:",
        round(similarity_scores[index], 3)
    )

print("\nCosine Similarity Calculation Completed!")

# STEP 14: RECOMMENDATION FUNCTION

def recommend_movies(title, num_recommendations=10):

    # Find the selected title
    matches = df[
        df['title'].str.lower().str.strip() ==
        title.lower().strip()
    ]

    # Check whether the title exists
    if matches.empty:
        print("\nSorry! Title not found in Netflix dataset.")
        return

    # Get title index
    title_index = matches.index[0]

    # Calculate similarity scores
    similarity_scores = cosine_similarity(
        tfidf_matrix[title_index],
        tfidf_matrix
    ).flatten()

    # Exclude selected title
    similarity_scores[title_index] = -1

    # Get top recommendations
    similar_indices = similarity_scores.argsort()[::-1]

    print(f"\nRecommendations for: {df.iloc[title_index]['title']}")
    print("-" * 60)

    count = 0

    for index in similar_indices:

        recommended_title = df.iloc[index]['title']

        print(f"\nTitle: {recommended_title}")
        print(f"Type: {df.iloc[index]['type']}")
        print(f"Genre: {df.iloc[index]['listed_in']}")
        print(f"Similarity Score: {similarity_scores[index]:.3f}")

        count += 1

        if count == num_recommendations:
            break

    print("\nRecommendation Generation Completed!")


# Take input from user
user_title = input("\nEnter a Netflix title: ")

recommend_movies(user_title, 10)

# STEP 15: MODEL EVALUATION

print("\n--- MODEL EVALUATION ---")

# Find selected title
selected_index = df[
    df['title'].str.lower().str.strip() ==
    user_title.lower().strip()
].index[0]

# Get original genres
original_genres = set(
    df.iloc[selected_index]['listed_in'].lower().split(', ')
)

# Calculate top 10 recommendations again
scores = cosine_similarity(
    tfidf_matrix[selected_index],
    tfidf_matrix
).flatten()

scores[selected_index] = -1

top_indices = scores.argsort()[::-1][:10]

# Evaluate genre similarity
relevant_count = 0

for index in top_indices:

    recommended_genres = set(
        df.iloc[index]['listed_in'].lower().split(', ')
    )

    common_genres = original_genres.intersection(
        recommended_genres
    )

    if common_genres:
        relevant_count += 1

# Calculate Precision@10
precision = relevant_count / 10

print("Selected Title:", df.iloc[selected_index]['title'])
print("Recommendations Evaluated:", 10)
print("Recommendations Sharing At Least One Genre:", relevant_count)
print("Precision@10:", round(precision, 2))

print("\nModel Evaluation Completed Successfully!")



