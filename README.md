# Kaggle-Obesity-Risk-Prediction
Machine learning classification of obesity risk using demographic, biological, and lifestyle data

# Project Overview

This project used machine learning to predict the risk of obesity in individuals using demographic, lifestyle, and biological data. The main goal of this project is to explore the relationship between different factors and how accurately they can predict obesity. Using this dataset from Kaggle, I performed exploratory data analysis, processed categorical and numerical data, and finally developed a classification model for the obesity levels used. I used logistic regression as well as XGBoost. XGBoost achieved a validation rate of 91.06%, which outperform logistic regression which had a validation rate of 86.85%. This shows me that XGBoost was better at identifying patterns in the dataset. After submitting it on Kaggle, the model achieved a public leaderboard accuracy of 91.47% and a private leaderboard accuracy of 90.48%

## Dataset

This dataset came from Multi-Class Prediction of Obesity Risk, Kaggle Playground Series - Season 4, Episode 2. It contains biological, demographic, and lifestyle data, all of which may be associated with obesity levels and could possibly predict the level of obesity in someone. The dataset includes information about water consumption, physical activity, eating habits, and other lifestyle factors in day to day life.

| Dataset | Rows | Columns | Description |
|---|---|---|---|
| train.csv | 20,758 | 18 | Contains predictor variables and target class |
| test.csv | 13,840 | 17 | Contains predictor variables without target class |

#### Target Variable

The prediction target is N0beyesdad, a categorical variable that represents the 7 classes of weight/obesity

1. Insufficient Weight
2. Normal Weight
3. Overweight Level I
4. Overweight Level II
5. Obesity Type I
6. Obesity Type II
7. Obesity Type III

<img width="1188" height="590" alt="download" src="https://github.com/user-attachments/assets/f4fe87b3-2a90-4a90-b062-9c241ff9a7b2" />

This figure shows the distribution of all the obesity classes in the training dataset. Obesity Type III represented the largest group in this dataset, followed by obesity type II and normal weight. Meanwhile overweight I and II represented the smallest groups in this dataset.

### Feature Overview

The dataset contains 16 predictor variables, consisting of 8 numerical and 8 categorical features. These variables describe demographic, physical, and lifestyle characteristics used to predict obesity classification.

#### Numerical Features

| Variable | Description | Type |
|---|---|---|
| Age | Individual's age | Numerical |
| Height | Individual's height | Numerical |
| Weight | Individual's weight | Numerical |
| FCVC | Frequency of vegetable consumption | Numerical |
| NCP | Number of meals consumed per day | Numerical |
| CH2O | Daily water consumption | Numerical |
| FAF | Frequency of physical activity | Numerical |
| TUE | Time spent using technological devices | Numerical |

<img width="1789" height="889" alt="Disstribution of Numerical Variables" src="https://github.com/user-attachments/assets/d971bb63-74a5-4301-b8c0-3b8de47806ef" />

These histograms show the distribution of the 8 numerical variables in this dataset. Age seems to be most prominent between 18-25, while height seems to have a very normal distribution, with a noticeable park around the middle. Weight also seemed to be very widespread across. Overall these histograms helped me find patterns in the data I am working with and how the numerical variables could affect the results.

#### Categorical Features

| Variable | Description | Type |
|---|---|---|
| Gender | Individual's gender | Categorical |
| family_history_with_overweight | Whether there is a family history of overweight | Categorical |
| FAVC | Frequent consumption of high-calorie food | Categorical |
| CAEC | Food consumption between meals | Categorical |
| SMOKE | Whether the individual smokes | Categorical |
| SCC | Whether the individual monitors calorie consumption | Categorical |
| CALC | Frequency of alcohol consumption | Categorical |
| MTRANS | Main mode of transportation | Categorical |

<img width="1589" height="1990" alt="Categorical Variables by Class" src="https://github.com/user-attachments/assets/90f90188-cc07-4a89-be44-03c40831b8ba" />

These graphs compare the 8 categorical variables in this dataset across the 7 obesity/weight classes. Family history was the most noticable or eye catching graph on here, with a large part of the dataset having family history of obesity, and most of the people who do, are overweight or are in a class of obesity. Other categorical variables such as frequency of high calorie foods (FAVC) was also common across all of the groups

Other variables such as frequency of meals (CAEC), alcohol consumption (CALC), and mode of transportation (MTRANS), showed differences in classes, but I did notice higher peaks in Obesity Class Type III for these. overall, these historgrams helped understand the data more and what I could expect.

<img width="1097" height="790" alt="download (1)" src="https://github.com/user-attachments/assets/651f4e90-b06b-4ae0-b367-69f71214bca1" />

This correlation heatmap shows the relationships between between numerical values in the dataset. Weight and age had the highest correlation at 0.44, with weight and height not much behind at 0.42. Age had both of the two lowest correlations here with physical activity frequency (-0.28) and technology usage time (-0.30). The rest of the relationships in the heat map are relatively weak.

#### Data Preparation

Before training the models I removed the ID column and separated the features into categorical and numerical variables. I checked the dataset for any missing values, repeats, etc and found no observations that could have required some type of correction.

I also used the IQR method to identify any potential outliers in the dataset. Although some observations were found to be outliers, reviewing the data, it did not seem as if there had been any actual errors. Therefore, I kept the data the same, rather than removing or making any corrections to it. I also used StandardScalar for the numerical variables to standardize the data to their scales. For categorical features they were transformed with OneHot Encoder, which made it easier to use the categorical variables in a numerical format.

Finally, the training dataset was divided into 80% training set and 20% testing set with stratified sampling. This alowed me to keep the general distribution of the original dataset.

## Problem Formulation

The project was created as a multiclass classification task. The main goal was to use physical, lifestyle, and biological data to predict to predict an individuals obesity classification. 

The input variables involved 16 features that involved demographic,  biological, and lifestyle characteristics including, gender, weight, height, eating habits, and physical activity. The output is  N0Beyesdas, which is what classifies the obesity classes ranging from Insufficient Weight to Obesity Type III.

Two classification models were used for this project, Logistic Regression which was used as the baseline model to establish a performance benchmark. XGBoost was used as an additional model, to see if a more complex model could more accurately predict obesity. 

The original training dataset was divided into 80% training and 20% testing using stratified sampling. Model performance was evaluated with validation accuracy, and other evaluation emtrics like a confusion matrix were used. After the better model was selected, I then used the model on the test dataset, which did not contain the class labels.

## Training

Logistic Regression was used as the baseline model, then XGBoost was used to if a more complex model could potentially create more accurate results. 

#### Logistic Regression

Logistic Regression was used as the baseline model to establish an initial benchmark. It provided a good starting point for me to see whether a more complex model would perform better and achieve a higher validation accuracy.

This model achieved a 86.85% validation accuracy

#### XGBoost

XGBoost was selected as the second model to determine whether a more complex model could possibly improve classification performance. Unlike Logistic Regression, XGBoost uses a tree-based algorithm, with each new tree attempting to improve on the previous one.

These parameters were used:

| Parameter | Value |
|---|---:|
| Estimators | 300 |
| Max Depth | 6 |
| Learning Rate | 0.05 |
| Subsample | 0.8 |
| Column Sample | 0.8 |
| Random State | 42 |

These parameters were selected as reasonable setting based on research of other projects and LLMs.

XGBoost obtained a 91.06 validation accuracy, performing 4.21% better than Logistic Regression

Due to its better performance, XGBoost was selected as the final model and used for the testing dataset.

<img width="1189" height="690" alt="download (2)" src="https://github.com/user-attachments/assets/de9a9680-1c56-4b44-978d-f59f641b5190" />

This graph shows us which features contributed the most to the XGBoost model's prediction. Gender (Female) had the highest importance, followed by weight and Gender (Male). Frequency of vegetable consumption (FCVC) was also one of the most important features for this model. Other variables, such as eating habits, family history of overweight, and water consumption were also important for the model. This shows us that the model relied on a combination of demographic, biological, and lifestyle data when it predicted obesity.

## Difficulties and Limitations

One of the main challenges was distinguishing between obesity classes with similar characteristics. As we can see in the confusion matrix below, XGBoost confused Overweight level I and Overweight Level II the most. This likely means the 2 groups share similar characteristics and XGBoost had a tougher time differentiating between the two.

Another limitation or concern I had is the relationship between weight, height, and obesity classification. Since weight and height are essentially what create a BMI score, they may over power other features in this dataset for predicting obesity levels. Which could mean lifestyle factors may also not have a high accuracy, and the model could have used height and weight more than other features for this reason.

I also had some trouble setting up the parameters which made me have to do some more research on the parameters I should set up through online research and LLMs.

<img width="552" height="470" alt="download (3)" src="https://github.com/user-attachments/assets/0b920e6c-6c64-419e-bb87-9e4bc21286e9" />

## Performance Comparison

The performance of Logistic Regression vs XGBoost was compared using the accuracy on the 20% validation dataset. This allowed me to use observations that were not initially used when performing the training.

| Model | Accuracy Score |
|---|---:|
| Logistic Regression | 86.85% |
| XGBoost | 91.06% |

XGBoost performed better by 4.21% when compared to logistic regreesion.

| Kaggle Leaderboard | Accuracy Score |
| --- | ---:|
| Public Leaderboard | 0.91473 |
| Private Leaderboard | 0.90480 |

Using the test dataset the public leaderboard score was slightly higher than the private leaderboard. The results also seemed to consistent with other models that were submitted.

## Conclusion and Future Work

This project showed how demographic, biological, and lifestyle characteristics all can be used to predict obesity classifications with this dataset. XGBoost outperformed the baseline model, Logistic Regression, achieving a validation accuracy of 91.06% and a public Kaggle score of 0.91473 when using the testing dataset.

The most important features for this model happened to be Gender and Weight in this models ability to predict the risk of obesity, but it used several variables overall to do it. But we did see the model struggle a little more when it came to differentiating between similar classes, especially Overweigtht Type I and Overweight Type II.

If I continued this project, I would for a way to improve the accuracy between similar classes to reduce the confusion between those two, by potentially editing the parameters to some that could may suit the dataset more. I would also like to see how well it'd perform with data outside of this dataset to put it to a real world test.

Overall, this project allowed me to apply data science and machine learning skills into my major of Exercise Science, by distinguishing between different weight classes and looking at different features such as physical activity, water consumptions, and more.

### How to Reproduce Results

The project was developed in Python with Colab. To reproduce analysis and results:
1. Download train.csv and test.csv from the Kaggle competition page found in the citations below
2. Download or clone the repository
3. Open Obesity_Risk_Kaggle_Project.ipynb in Colab
4. Upload both datasets into the notebook
5. Run notebook cells in order

### File Overview

| File | Description |
|---|---:|
| README.md | Project overview and explanation |
| Obesity_Risk_Kaggle_Final_Project.ipynb | Jupyter Notebook |
| train.csv | Training dataset from Kaggle |
| test.csv | Testing dataset from Kaggle |
| Obesity Class Distribution | Graph of 7 Obesity Classes |
| Categorial Variables by Class | Histograms of Categorical Variables |
| Spearman Correlation Graph | Heatmap of Correlation |
| Top XGBoost Features | Most important features needed for XGBoost |
| XGBoost Confusion Matrix | Confusion matrix for XGBoost |
  
### Citations

1. Kaggle (2024), Multi-Class Prediction Prediction of Obesity Risk: Playground Series - Season 4 Episode 2. https://www.kaggle.com/competitions/playground-series-s4e2
2. XGBoost Developers. XGBoost documentation. https://xgboost.readthedocs.io/
3. Scikit-learn. Scikit-learn: Machine learning in Python. https://scikit-learn.org/


