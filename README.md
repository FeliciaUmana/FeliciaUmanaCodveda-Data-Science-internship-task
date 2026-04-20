# Codveda-Data-Science-internship-task
This project documents a complete Data Science learning path built entirely in Python. Each task builds on the previous one — starting with collecting raw data from the web, cleaning it, analysing it, and finally building machine learning models that make real predictions.

All projects use the **books.toscrape.com** dataset (scraped from scratch) as the foundation, with additional datasets introduced at intermediate and advanced levels.



## 🟢 Level 1 — Basic

> **Goal:** Collect, clean and understand raw data from scratch.

---

### Task 1 — Data Collection and Web Scraping

**File:** `level_1_basic/01_web_scraping/web_scraping.py`

**Description:**
Built a fully automated web scraper using Python that visits all 50 pages of [books.toscrape.com](http://books.toscrape.com) and extracts detailed information about 1,000 books.

**What It Does:**
- Sends HTTP requests to each page using `requests`
- Parses HTML content using `BeautifulSoup`
- Extracts book title, category, rating, price and availability
- Handles connection errors and timeouts gracefully
- Saves all 1,000 records to a CSV file

### Task 2 — Data Cleaning and Preprocessing

**Description:**
Transformed the raw scraped data into a clean, analysis-ready dataset by handling missing values, removing noise, encoding categories and normalizing numerical columns.

**What It Does:**
- Checks and handles missing values (fillna, dropna)
- Extracts stock numbers from messy text using regex
- Removes the £ symbol and converts Price to float
- Detects and removes outliers using the IQR method
- Converts Rating words → numbers using manual mapping
- Label encodes the Availability column
- One-hot encodes the Category column (50 categories)
- Normalizes Price, Rating and Stock using MinMaxScaler
- Saves the final cleaned dataset to CSV


**Output:**
```
books_cleaned.csv — 1,000 rows × 57 columns
(original columns + encoded categories + scaled features)
```

---

### Task 3 — Exploratory Data Analysis (EDA)

**File:** `level_1_basic/03_exploratory_data_analysis/eda.py`

**Description:**
Investigated the cleaned dataset deeply to uncover patterns, trends and relationships between features using statistical analysis and visualizations.

**What It Does:**
- Computes summary statistics (mean, median, variance, mode)
- Plots price distribution with histogram and KDE curve
- Visualizes books per category with a bar chart
- Compares price distribution across ratings with box plots
- Plots price vs rating with a scatter plot
- Builds a correlation heatmap between numerical features
- Generates a full written EDA insights report


**Key Concepts Learned:**
- Descriptive statistics
- Data visualization types and when to use each
- Correlation analysis
- Interpreting distributions and outliers


## 🟡 Level 2 — Intermediate

> **Goal:** Build machine learning models that learn from data and make predictions.

---

### Task 1 — Predictive Modeling (Regression)

**File:** `level_2_intermediate/01_predictive_modeling_regression/regression.py`

**Description:**
Built and compared three regression models to predict book prices using features like Rating, Stock and Availability. Also experimented with the California Housing dataset for stronger real-world results.

**What It Does:**
- Defines features (X) and target variable (y = Price)
- Splits data into 80% training and 20% testing
- Trains Linear Regression, Decision Tree and Random Forest
- Evaluates each model with MSE, RMSE and R² score
- Visualizes actual vs predicted prices for all 3 models
- Extracts and visualizes Random Forest feature importance
- Compares all models in a final summary table

**Key Concepts Learned:**
- Train/test splitting
- Linear Regression, Decision Trees, Random Forest
- MSE, RMSE and R² evaluation metrics
- Feature importance
- Overfitting and underfitting



### 📌 Task 2 — Classification with Logistic Regression

**File:** `level_2_intermediate/02_classification_logistic_regression/classification.py`

**Description:**
Built a multi-class flower species classifier using the famous Iris dataset. Trained and compared four classification models and evaluated them using accuracy, precision, recall and ROC curves.

**What It Does:**
- Loads the Iris dataset (150 flowers, 3 species, 4 features)
- Scales features using StandardScaler
- Splits data 80/20 for training and testing
- Trains Logistic Regression, Decision Tree, Random Forest and SVM
- Evaluates using accuracy, precision, recall and F1-score
- Plots confusion matrix for each model
- Draws ROC curves with AUC scores
- Compares all 4 models in a final bar chart


**Key Concepts Learned:**
- Binary vs multi-class classification
- Logistic Regression, Decision Tree, Random Forest, SVM
- Accuracy, Precision, Recall, F1-Score
- Confusion matrix interpretation
- ROC curve and AUC score

**Model Results:**
```
Model                  Accuracy   Precision   Recall    F1
Logistic Regression    96.67%     96.67%      96.67%    96.67%
Decision Tree          96.67%     96.67%      96.67%    96.67%
Random Forest         100.00%    100.00%     100.00%   100.00%  🏆
SVM                   100.00%    100.00%     100.00%   100.00%  🏆
```

---

## 🔴 Level 3 — Advanced

> **Goal:** Apply advanced techniques to sequential data and unstructured text data.

---

###  Task 1 — Time Series Analysis and Forecasting

**File:** `level_3_advanced/01_time_series_analysis/time_series.py`

**Description:**
Analysed and forecasted monthly airline passenger data from 1949 to 1960 using decomposition, smoothing techniques and the ARIMA model.

**What It Does:**
- Loads and plots the classic AirPassengers dataset
- Decomposes the series into Trend, Seasonality and Residual
- Applies Moving Average (3, 12, 24 months)
- Applies Triple Exponential Smoothing (Holt-Winters)
- Tests for stationarity using the ADF test
- Applies differencing to achieve stationarity
- Plots ACF and PACF to determine ARIMA parameters
- Trains ARIMA(2,1,2) model on 80% of data
- Forecasts last 12 months and compares with actual
- Plots 24-month future forecast with confidence intervals
- Evaluates with RMSE and MAPE metrics


**Key Concepts Learned:**
- Time series components (Trend, Seasonality, Residual)
- Additive vs Multiplicative decomposition
- Moving averages and exponential smoothing
- Stationarity and the ADF test
- Differencing
- ACF and PACF plots
- ARIMA model parameters (p, d, q)
- RMSE and MAPE evaluation


###  Task 2 — Natural Language Processing (NLP) — Text Classification

**File:** `level_3_advanced/02_nlp_text_classification/nlp_spam_detection.py`

**Description:**
Built a spam detection system that reads SMS text messages and automatically classifies them as spam or legitimate (ham) using NLP preprocessing, TF-IDF vectorization and multiple classification models.

**What It Does:**
- Loads 5,574 real SMS messages (spam vs ham dataset)
- Visualizes message length distribution for spam vs ham
- Preprocesses text:
  - Converts to lowercase
  - Tokenizes into individual words
  - Removes stopwords (the, is, a, an...)
  - Removes punctuation and special characters
  - Lemmatizes words to their root form
- Converts text to numbers using TF-IDF (5,000 features)
- Uses unigrams and bigrams (word pairs)
- Trains Naive Bayes, Logistic Regression and Linear SVM
- Evaluates using Accuracy, Precision, Recall and F1-Score
- Plots confusion matrices for all 3 models
- Identifies top 20 spam and ham indicator words
- Tests model on custom messages in real time


**Key Concepts Learned:**
- Text preprocessing pipeline
- Tokenization, stopword removal, lemmatization
- TF-IDF vectorization
- N-grams (unigrams and bigrams)
- Naive Bayes for text classification
- Precision vs Recall tradeoff
- F1-Score for imbalanced datasets

**Model Results:**
```
Model                  Accuracy   Precision   Recall    F1
Naive Bayes            97.67%     96.34%      91.03%    93.61%
Logistic Regression    98.39%     98.25%      92.31%    95.19%  🏆
Linear SVM             98.21%     97.41%      92.31%    94.79%

Top Spam Words:  free, winner, prize, claim, urgent, click, cash
Top Ham Words:   ok, going, time, tomorrow, home, good, know
```

##  Datasets Used

| Dataset | Source | Used In |
|---|---|---|
| Books to Scrape | [books.toscrape.com](http://books.toscrape.com) | Level 1 (all tasks) + Level 2 Task 1 |
| Iris Flowers | Built into scikit-learn | Level 2 Task 2 |
| AirPassengers | Built into statsmodels | Level 3 Task 1 |
| SMS Spam Collection | [UCI / Kaggle](https://www.kaggle.com) | Level 3 Task 2 |

---

##  Skills Demonstrated

| Skill | Tools |
|---|---|
| Web Scraping | requests, BeautifulSoup |
| Data Cleaning | pandas, scikit-learn |
| Data Visualization | matplotlib, seaborn |
| Statistical Analysis | pandas, numpy |
| Regression Modeling | scikit-learn |
| Classification | scikit-learn |
| Time Series | statsmodels |
| NLP | nltk, scikit-learn |

---



##  Author

FeliciaUmana
- GitHub: https://github.com/FeliciaUmana


