# CardioSphere
### Cardiovascular Risk Classification & Anomaly Detection System

CardioSphere is a Python-based machine learning project that explores cardiovascular risk classification using human vital-sign data. It uses supervised machine learning algorithms to classify records into High Risk and Low Risk categories and is designed to include unsupervised anomaly detection using Isolation Forest.

> **Disclaimer:** This is an educational machine learning project using a dataset that may be synthetic. It is not a clinically validated model and must not be used for medical diagnosis or treatment decisions.

## Project Objectives

- Analyse human vital-sign data using Python and SQL.
- Store and retrieve structured data using PostgreSQL.
- Perform exploratory data analysis and preprocessing.
- Train and evaluate classification models.
- Compare Logistic Regression and Random Forest.
- Explore anomaly detection using Isolation Forest.

## Technology Stack

- Python 3.10
- PostgreSQL
- Pandas and NumPy
- Scikit-learn
- SQLAlchemy
- psycopg2
- Matplotlib and Seaborn

## Machine Learning Models

### 1. Logistic Regression
A supervised classification algorithm used as a baseline model.

- Accuracy: **81.74%**

### 2. Random Forest
An ensemble learning algorithm that combines multiple decision trees.

- Accuracy: **99.97%**

These results are specific to the dataset and do not establish real-world medical prediction performance.

## Dataset

Human Vital Sign Dataset 2024.

The dataset contains approximately 200,020 records covering:

- Heart rate
- Respiratory rate
- Body temperature
- Oxygen saturation
- Blood pressure
- Age, gender, weight and height
- Derived health-related features
- Risk category

The raw dataset is not included in this repository.

## Project Structure

```text
CardioSphere/
│
├── dataset/
│   └── raw/
│
├── models/
│   ├── logistic_regression.py
│   └── random_forest.py
│
├── src/
│   ├── db.py
│   ├── data_loader.py
│   ├── eda.py
│   └── preprocessing.py
│
├── reports/
├── sql/
├── main.py
├── .gitignore
└── README.md
```

## Current Progress

- [x] PostgreSQL database integration
- [x] Data extraction using SQLAlchemy and Pandas
- [x] Exploratory Data Analysis
- [x] Data preprocessing
- [x] Logistic Regression training and evaluation
- [x] Random Forest training and evaluation
- [ ] Isolation Forest anomaly detection
- [ ] Final model comparison and documentation

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies.
4. Configure PostgreSQL credentials in a `.env` file.
5. Create and populate the required database tables.
6. Run:

```bash
python main.py
```

## Author

Ayush Dere

Information Technology | Machine Learning | Python | SQL