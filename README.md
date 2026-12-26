# Hotel-Reviewer-Score-Prediction
Capstone project for [ML Zoomcamp 2026](https://datatalks.club/courses/ml-zoomcamp/2026) by DataTalks.Club.


## Problem
Given a hotel review on Booking.com, can we predict whether the reviewer gave a high score — based on the word count of his/her negative or positive word count, as well as the travel details?

Using the 515K Hotel Reviews in Europe dataset (1,493 hotels, scraped from Booking.com), this is framed as a binary classification problem. The target threshold is determined through EDA on the Reviewer_Score distribution.

##Features
Though this model is built for NLP/sentiment analysis use case, to leverage this dataset for my final ML Zoomcamp capstone project, I will focus on its tabular features only without using any NLP:

- Hotel: Average_Score, Total_Number_of_Reviews, location (lat, lng)
- Review: pre-computed word counts (negative/positive), presence of placeholder text
- Reviewer: nationality, review history
- Trip context: parsed from Tags — trip type, traveler type, nights stayed

## Models 
Logistic Regression → Decision Tree → Random Forest → XGBoost

## Repo Structure
```
├── notebook.ipynb       # EDA + model training
├── train.py             # final training script
├── predict.py           # FastAPI inference endpoint
├── Dockerfile
└── README.md
```
