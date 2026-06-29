# Credit Scoring Model

## Project Overview

This project develops a machine learning-based credit scoring system to predict whether a loan applicant is creditworthy. The system analyzes historical financial information such as account balances, employment duration, loan amount, credit history, and demographic details to classify customers as either **Good** or **Bad** credit risks.

The project compares multiple classification algorithms and selects the best-performing model based on standard evaluation metrics.

---

## Objectives

* Analyze and preprocess customer financial data.
* Perform exploratory data analysis (EDA).
* Build multiple machine learning models.
* Compare model performance using standard metrics.
* Identify the most influential features affecting creditworthiness.
* Enable predictions for new customers using the trained model.

---

## Dataset Information

* Number of records: 1000
* Number of features: 20
* Target variable: `creditScore`
* Classes:

  * `good`
  * `bad`

The dataset contains information including:

* Checking account balance
* Credit duration
* Credit history
* Loan purpose
* Loan amount
* Savings account balance
* Employment duration
* Installment rate
* Age
* Housing type
* Number of existing credits
* Job type
* Number of dependents
* Telephone availability
* Foreign worker status

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Joblib
* OpenPyXL
* VS Code

---

## Machine Learning Algorithms

The following algorithms were implemented and compared:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

---

## Project Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Feature Encoding
5. Feature Scaling
6. Train-Test Split
7. Model Training
8. Model Evaluation
9. Feature Importance Analysis
10. Prediction on New Customers

---

## Evaluation Metrics

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC Score
* Confusion Matrix

---

## Results

The project compares all implemented algorithms and selects the best-performing model based on evaluation metrics.

The Random Forest model achieved the highest overall performance and was chosen as the final model for prediction.

---

## Feature Importance

Feature importance analysis identified major factors influencing creditworthiness, including:

* Loan Amount
* Credit Duration
* Credit History
* Checking Account Balance
* Age
* Number of Existing Credits

---

## Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Train and evaluate models:

```bash
python main.py
```

Predict a new customer's creditworthiness:

```bash
python test_prediction.py
```

---

## Future Enhancements

* Build a web interface using Streamlit.
* Add SHAP or LIME explainability methods.
* Integrate real-time banking datasets.
* Experiment with XGBoost and LightGBM.
* Deploy the model as a REST API.

---

## Conclusion

This project demonstrates the practical application of machine learning in financial risk assessment. By analyzing historical customer data and comparing multiple classification techniques, the system provides reliable support for automated creditworthiness prediction. The approach can help financial institutions make faster, more objective, and data-driven lending decisions.
