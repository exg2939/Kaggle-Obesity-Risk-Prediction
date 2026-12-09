# Kaggle-Obesity-Risk-Prediction
Machine learning classification of obesity risk using demographic, biological, and lifestyle data

## Project Overview

This project used machine learning to predict the risk of obesity in individuals using demographic, lifestyle, and biological data. The main goal of this project is to explore the relationship between different factors and how accurately they can predict obesity. Using this dataset from Kaggle, I performed exploratory data analysis, processed categorical and numerical data, and finally developed a classification model for the obesity levels used. I used logistic regression as well as XGBoost. XGBoost achieved a validation rate of 91.06%, which outperform logistic regression which had a validation rate of 86.85%. This shows me that XGBoost was better at identifying patterns in the dataset.

## Dataset

This dataset came from Multi-Class Prediction of Obesity Risk, Kaggle Playground Series - Season 4, Episode 2. It contains biological, demographic, and lifestyle data, all of which may be associated with obesity levels.

The prediction target is N0beyesdad, which is a categorical variable containing the seven obesity classes in this dataset. Before actually training the models I removed the ID column and also separated all categorical and numerical data. I also had to use StandardScalar to standardize numerical features.


<img width="1188" height="590" alt="download" src="https://github.com/user-attachments/assets/d16d1c97-78b8-453c-843d-7a34c7d14364" />


<img width="1097" height="790" alt="download (1)" src="https://github.com/user-attachments/assets/97ce3624-4161-4f94-95d4-4409a815de1d" />

<img width="1189" height="690" alt="download (2)" src="https://github.com/user-attachments/assets/9c8ae6a6-d01c-434e-87a7-22948dd27ef5" />

<img width="552" height="470" alt="download (3)" src="https://github.com/user-attachments/assets/385e0455-b6f0-4c9d-bcbe-e03af2daaa34" />


