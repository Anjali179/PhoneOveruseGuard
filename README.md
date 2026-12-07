# PhoneOveruseGuard – Smartphone Usage Analysis and Overuse Prediction System

## About the Project

PhoneOveruseGuard is a machine learning-based application designed to analyze smartphone usage patterns and predict potential smartphone overuse. It uses lifestyle and digital behavior factors to assess usage habits and provide meaningful insights.

## Features

- **Dashboard:** Overview of smartphone usage patterns.
- **Usage Assessment:** Predicts potential smartphone overuse based on user inputs.
- **Insights & Analytics:** Presents usage-related insights and visualizations.
- **Prediction System:** Uses a trained Random Forest classification model.

## Machine Learning Workflow

- Data preprocessing and feature engineering
- Exploratory Data Analysis (EDA)
- Model training and evaluation
- Hyperparameter tuning using GridSearchCV
- Model selection using performance evaluation

**Selected Model:** Random Forest Classifier

**Model Accuracy:** 86.83%

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Web Application:** Streamlit
- **Model Storage:** Joblib

## Dataset

The project uses the *Predicting Smartphone Addiction* dataset from Kaggle Playground Series – Season 6, Episode 8, containing 100,000 records.

Target variable: `addicted_label`

- `0` – Non-overuse
- `1` – Potential overuse

## Project Structure

```text
PhoneOveruseGuard/
│
├── app.py
├── PhoneOveruseGuard Colab.ipynb
├── random_forest_model.joblib
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

## How to Run the Application

1. Clone the repository:

```bash
git clone https://github.com/Anjali179/PhoneOveruseGuard.git
```

2. Navigate to the project folder:

```bash
cd PhoneOveruseGuard
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Goal

To demonstrate how machine learning can be applied to smartphone usage analysis and potential overuse prediction through an interactive application.