# Netflix Content Recommendation System

## Project Overview
The Netflix Content Recommendation System is a Machine Learning project that recommends similar movies and TV shows based on their content features, including genres, categories, directors, countries, and ratings.

## Objective
To build a content-based recommendation system that helps users discover similar Netflix titles based on their selected movie or TV show.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity

## Dataset
The project uses a Netflix dataset containing 8,790 records and 10 columns, including:
- Show ID
- Type
- Title
- Director
- Country
- Date Added
- Release Year
- Rating
- Duration
- Listed In

## Project Workflow

1. Load the Netflix dataset.
2. Check missing values and duplicate records.
3. Preprocess the content features.
4. Convert text data into numerical features using TF-IDF Vectorization.
5. Calculate similarity using Cosine Similarity.
6. Generate recommendations based on the selected title.
7. Evaluate recommendation quality using Precision@10.

## Model Evaluation
The model was tested using the title **Ganglands**.

- Recommendations evaluated: 10
- Recommendations sharing at least one genre: 8
- Precision@10: 0.80 (80%)

## How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Python file

```bash
py main.py
```

### Step 3: Enter a Netflix title

Enter a movie or TV show title available in the dataset to receive similar recommendations.

## Expected Output
The system displays:
- Recommended Netflix titles
- Type of content
- Genre
- Similarity score

## Conclusion
This project demonstrates how Machine Learning and Natural Language Processing techniques can be used to build a content-based recommendation system. TF-IDF and Cosine Similarity help identify and recommend similar Netflix titles.