# PennyWise AI — Intelligent Personal Expense Manager

An advanced, beginner-friendly Python project with an interactive dashboard and a local AI finance agent.

## Features
- Automatic expense categorization using TF-IDF + Logistic Regression.
- Unusual transaction detection using Isolation Forest.
- Month-end budget forecasting based on current daily spending.
- AI agent that summarizes finances and suggests practical spending adjustments.
- SQLite persistence, monthly budget management, charts, CSV import/export, and demo data.
- Local-first design: no API key or cloud account is required.

## Requirements
- Python 3.10 or newer
- Internet access for the first-time package installation

## Run on Windows
1. Extract the ZIP file.
2. Open the extracted folder in VS Code or PowerShell.
3. Create a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

4. Install packages:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Start the app:

   ```powershell
   streamlit run app.py
   ```

6. Streamlit opens the dashboard in your browser. If it does not, open the local URL shown in the terminal (usually `http://localhost:8501`).

## First use
- Choose **Dashboard → Load sample expenses** to explore the charts and alerts.
- Choose **Budgets** to set a monthly budget.
- Use **Add expense** to enter your own transactions.
- Ask questions in **AI Finance Agent**.
- Use **Import / Export** to import or download CSV records.

## CSV format
Required columns: `date`, `description`, `amount`
Optional columns: `category`, `payment_method`, `note`

Example:
```csv
date,description,amount,category
2026-12-01,Campus lunch,180,Food
2026-12-02,Bus pass,450,Transport
```

## Project structure
```text
Intelligent_Personal_Expense_Manager/
├── app.py              # Streamlit dashboard and pages
├── ai_engine.py        # ML classification, anomaly detection, forecasting, agent
├── database.py         # SQLite storage and demo data
├── requirements.txt
├── README.md
└── .gitignore
```

## AI components
1. **Category classifier:** a TF-IDF text vectorizer and Logistic Regression model trained on starter examples. The starter dataset is intentionally small; add more labeled examples to improve accuracy for your own transaction descriptions.
2. **Anomaly detection:** Isolation Forest identifies transaction amounts that differ from the recorded history. A flagged transaction is a review prompt, not proof of fraud.
3. **Budget forecast:** projects month-end spending by scaling current month spending by elapsed days. It is a simple baseline, not a guarantee.
4. **AI agent:** combines budget status, category totals, anomaly flags, and rule-based recommendations into an explainable response. It runs locally and does not send financial data to an external AI service.

## Data and privacy
Your expenses are stored in `expenses.db` in this folder. Keep the database private, and back it up before deleting or moving the project. Do not use real bank credentials or payment card numbers.

## Troubleshooting
- If `streamlit` is not recognized, activate the virtual environment and run `python -m streamlit run app.py`.
- If package installation fails, update pip with `python -m pip install --upgrade pip`.
- If you want to reset the demo, close the app and delete `expenses.db`; it will be recreated on next run.
