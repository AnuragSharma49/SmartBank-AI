# SmartBank AI — Loan Default Risk Prediction

An educational end-to-end Machine Learning Engineering prototype that predicts customer loan-default risk (`0` = Non-Default, `1` = Default) from customer and loan attributes.

> **Disclaimer:** The current prototype trains on **10 synthetic records** (8 train / 2 test) without feature scaling. It is strictly for learning and demonstration — **not** for real lending, credit approval, or financial decisions.

## Current Features
- **MySQL Integration:** Connects to a local `smartbank` database (`customers` and `loans` tables) using credentials loaded from `.env` via `python-dotenv`.
- **Data Analysis & Training (`src/load_data.py`):** Runs an `INNER JOIN` into Pandas, performs EDA/visualizations, cleans data, engineers `loan_to_income_ratio`, trains a baseline `LogisticRegression` model, evaluates it (accuracy, confusion matrix, classification report), exports `customer_risk_report.csv`, and saves the model with `joblib`.
- **Prediction Script (`src/predict.py`):** Loads the saved model (`models/logistic_regression.pkl`) to predict default status and probability for a new customer (and logs predictions to `dataset/new_customer_predictions.csv`).
- **Streamlit Frontend (`app.py`):** Interactive web UI where users enter customer/loan details and view predicted status, default probability, and risk category (`Low` / `Medium` / `High Risk`).

## Tech Stack
- **Language:** Python 3.11 (Conda environment: `smartbank`)
- **Database:** MySQL + `mysql-connector-python`
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, Joblib
- **Frontend:** Streamlit
- **Config & Version Control:** `python-dotenv`, Git, GitHub

## Project Structure
```text
SmartBank-AI/
├── app.py                              # Streamlit web interface
├── database/
│   └── schema.sql                      # MySQL schema script (to be populated)
├── dataset/
│   └── new_customer_predictions.csv    # Logged predictions from predict.py
├── models/
│   └── logistic_regression.pkl         # Saved baseline Logistic Regression model
├── notebooks/                          # Exploratory notebooks (planned)
├── src/
│   ├── connect_db.py                   # MySQL connection test
│   ├── load_data.py                    # SQL load, EDA, training & model saving
│   └── predict.py                      # Single-customer prediction script
├── .env.example                        # Placeholder DB environment variables
├── .gitignore                          # Excludes .env and cache files
└── README.md
```

## Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/<YOUR_USERNAME>/SmartBank-AI.git
cd SmartBank-AI
```

### 2. Activate Conda environment & install packages
```bash
conda activate smartbank
pip install mysql-connector-python pandas numpy matplotlib seaborn scikit-learn sqlalchemy jupyterlab python-dotenv joblib streamlit
```

### 3. Configure environment variables
Create a `.env` file in the project root (never commit this file):
```env
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_mysql_password_here
DB_NAME=smartbank
```

### 4. Run the scripts
```bash
# Test database connection
python src/connect_db.py

# Load data, run EDA, train baseline model, and save .pkl
python src/load_data.py

# Run a single customer prediction
python src/predict.py

# Launch the Streamlit web app
streamlit run app.py
```

## Planned Roadmap
- [ ] Replace the 10 synthetic rows with a larger public loan-default dataset
- [ ] Refactor training into `src/train.py` with a `StandardScaler` + Scikit-learn `Pipeline`
- [ ] Compare baseline (`DummyClassifier`), `LogisticRegression`, and tree-based models (ROC-AUC, precision, recall, F1, threshold tuning)
- [ ] Refactor MySQL loading to use a SQLAlchemy engine and populate `database/schema.sql`
- [ ] Add a FastAPI prediction service (`POST /predict` with Pydantic validation)
- [ ] Add `requirements.txt`, analytics dashboard views, MLflow tracking, and Docker packaging