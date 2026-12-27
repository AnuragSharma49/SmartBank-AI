# SmartBank AI — Loan Default Risk Prediction

An educational Machine Learning project that predicts loan-default risk (`0` = Non-Default, `1` = Default) from customer and loan attributes using Python, MySQL, Scikit-learn, and Streamlit.

> **Note:** The model is currently trained on **10 synthetic records** (8 training / 2 testing) without feature scaling. It is built for learning and demonstration only — not for real lending, credit approval, or financial decisions.

## What Is Built
- **MySQL Database Connection (`src/connect_db.py`):** Connects to a local `smartbank` MySQL database (`customers` and `loans` tables linked by `customer_id`) using credentials loaded from `.env` via `python-dotenv`.
- **Data Loading, EDA & Model Training (`src/load_data.py`):**
  - Loads joined customer and loan records into a Pandas DataFrame using an `INNER JOIN`.
  - Prints dataset shape, columns, info, statistical summary, missing values, duplicate count, class distribution, and grouped averages.
  - Generates visualizations with Matplotlib and Seaborn (default count plot, credit score boxplot, annual income boxplot, and correlation heatmap).
  - Cleans the data (`drop_duplicates`, `dropna`) and engineers the `loan_to_income_ratio` feature (`loan_amount / annual_income`).
  - Splits data with stratified `train_test_split` (80% train / 20% test) and trains a `LogisticRegression` model.
  - Evaluates the model using accuracy score, confusion matrix plot, classification report, and default probabilities.
  - Classifies test customers into **Low Risk** (`< 30%`), **Medium Risk** (`30%–60%`), and **High Risk** (`> 60%`).
  - Exports test results to `customer_risk_report.csv` and saves the trained model to `models/logistic_regression.pkl` using `joblib`.
- **New Customer Prediction (`src/predict.py`):** Loads `models/logistic_regression.pkl`, predicts default status and probability for a customer input, and logs results to `dataset/new_customer_predictions.csv`.
- **Streamlit Web App (`app.py`):** Interactive browser interface where users enter customer and loan details, view the calculated `loan_to_income_ratio`, and see predicted status, default probability, progress bar, and risk category.
- **Secret Protection (`.gitignore`):** Keeps `.env` and Python cache files out of Git.

## Tech Stack
- **Language:** Python 3.11 (Conda environment: `smartbank`)
- **Database:** MySQL + `mysql-connector-python`
- **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`LogisticRegression`), Joblib
- **Web Interface:** Streamlit
- **Configuration & Version Control:** `python-dotenv`, Git, GitHub

## Project Structure
```text
SmartBank-AI/
├── app.py                              # Streamlit web interface
├── customer_risk_report.csv            # Test evaluation risk report
├── database/
│   └── schema.sql                      # Database schema file
├── dataset/
│   └── new_customer_predictions.csv    # Logged predictions from predict.py
├── models/
│   └── logistic_regression.pkl         # Saved Logistic Regression model
├── notebooks/
├── src/
│   ├── connect_db.py                   # MySQL connection test
│   ├── load_data.py                    # SQL load, EDA, training & model saving
│   └── predict.py                      # Single-customer prediction script
├── .gitignore                          # Excludes .env and cache files
└── README.md
```

## Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/<YOUR_USERNAME>/SmartBank-AI.git
cd SmartBank-AI
```

### 2. Activate Conda environment & install dependencies
```bash
conda activate smartbank
pip install mysql-connector-python pandas numpy matplotlib seaborn scikit-learn python-dotenv joblib streamlit
```

### 3. Configure `.env`
Create a `.env` file in the `SmartBank-AI` root folder:
```env
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_mysql_password_here
DB_NAME=smartbank
```

### 4. Run the project
Run all commands from the `SmartBank-AI` root folder:
```bash
# Test MySQL connection
python src/connect_db.py

# Load data, run EDA, train model, export report, and save .pkl
python src/load_data.py

# Predict for a new customer and log to CSV
python src/predict.py

# Launch the Streamlit app
streamlit run app.py
```

## Input Features Used by the Model
`age`, `annual_income`, `credit_score`, `employment_years`, `loan_amount`, `loan_term_months`, `interest_rate`, `loan_to_income_ratio`

**Target:** `defaulted` (`0` = Non-Default, `1` = Default)