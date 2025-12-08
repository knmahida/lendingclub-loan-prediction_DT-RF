# LendingClub Loan Prediction - Decision Tree & Random Forest

Machine learning project using LendingClub loan data to predict whether a borrower will repay their loan in full using Decision Tree and Random Forest classification models.

## Project Overview

This project analyzes loan repayment patterns from the LendingClub dataset and builds predictive models to classify whether a loan will be fully repaid or not. The analysis includes exploratory data analysis (EDA), feature engineering, and model comparison between Decision Tree and Random Forest classifiers.

## Notebook Structure

### 1. **Data Loading & Setup**
- Cell 1: Import essential libraries (pandas, numpy, matplotlib, seaborn)
- Cell 2: Enable inline matplotlib plotting
- Cell 3: Load loan dataset from CSV

### 2. **Exploratory Data Analysis (EDA)**
- Cell 4: Display dataset information (shape, dtypes, missing values)
- Cell 5: Show first few rows of the dataset
- Cell 6: Display summary statistics for numeric columns
- Cells 7-8: FICO score distribution analysis by credit policy and repayment status
- Cell 9: Count plot of loan purposes by repayment status
- Cell 10: Joint plot exploring FICO score vs. interest rate relationship
- Cell 11: Linear regression plots of interest rate vs. FICO, segmented by credit policy and repayment status

### 3. **Feature Engineering & Data Preparation**
- Cell 12: Define categorical features for encoding
- Cell 13: Apply one-hot encoding to categorical variables
- Cell 14: Preview the transformed dataset
- Cell 15: Import train_test_split function
- Cell 16: Define feature matrix (X) and target vector (y)
- Cell 17: Split data into training and testing sets (70-30 split)

### 4. **Decision Tree Model**
- Cell 18: Import DecisionTreeClassifier
- Cell 19: Instantiate Decision Tree model
- Cell 20: Train the Decision Tree on training data
- Cell 21: Generate predictions on test set
- Cell 22: Import classification evaluation metrics
- Cell 23: Display confusion matrix and classification report for Decision Tree

### 5. **Random Forest Model**
- Cell 24: Import RandomForestClassifier
- Cell 25: Instantiate Random Forest with 300 estimators
- Cell 26: Train the Random Forest on training data
- Cell 27: Generate predictions on test set
- Cell 28: Display confusion matrix and classification report for Random Forest

## Dataset

**File:** `loan_data.csv`
**Target Variable:** `not.fully.paid` (1 = loan not fully repaid, 0 = loan fully repaid)
**Key Features:** FICO score, interest rate, credit policy status, loan purpose, and other borrower characteristics

## Models

- **Decision Tree Classifier:** A baseline tree-based model that splits data based on feature values
- **Random Forest Classifier:** An ensemble method using 300 trees for improved prediction accuracy and robustness

## Requirements

- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

## Usage

Run the notebook cell by cell to:
1. Load and explore the LendingClub dataset
2. Visualize key relationships and distributions
3. Prepare features through encoding and train-test split
4. Train and evaluate Decision Tree and Random Forest models
5. Compare model performance using confusion matrix and classification metrics

## Results

Both models are evaluated on the test set using:
- **Confusion Matrix:** True positives, false positives, true negatives, false negatives
- **Classification Report:** Precision, recall, F1-score for each class

