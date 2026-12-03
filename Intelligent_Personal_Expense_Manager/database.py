import sqlite3
from pathlib import Path
import pandas as pd
from datetime import date, timedelta
import random

DB_PATH = Path(__file__).parent / "expenses.db"

def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            description TEXT NOT NULL,
            amount REAL NOT NULL,
            category TEXT NOT NULL,
            payment_method TEXT DEFAULT 'Other',
            note TEXT DEFAULT ''
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS budgets (
            month TEXT PRIMARY KEY,
            amount REAL NOT NULL
        )""")

def add_expense(expense_date, description, amount, category, payment_method="Other", note=""):
    with connect() as conn:
        conn.execute("INSERT INTO expenses(date,description,amount,category,payment_method,note) VALUES(?,?,?,?,?,?)",
                     (expense_date, description, amount, category, payment_method, note))

def get_expenses():
    with connect() as conn:
        return pd.read_sql_query("SELECT * FROM expenses ORDER BY date DESC, id DESC", conn)

def delete_expense(expense_id):
    with connect() as conn:
        conn.execute("DELETE FROM expenses WHERE id=?", (expense_id,))

def get_budget(month):
    with connect() as conn:
        row = conn.execute("SELECT amount FROM budgets WHERE month=?", (month,)).fetchone()
        return float(row["amount"]) if row else 0.0

def set_budget(month, amount):
    with connect() as conn:
        conn.execute("INSERT INTO budgets(month,amount) VALUES(?,?) ON CONFLICT(month) DO UPDATE SET amount=excluded.amount",
                     (month, float(amount)))

def seed_demo_data():
    if not get_expenses().empty:
        return
    today = date.today()
    samples = [
        ("Campus lunch", 180, "Food"), ("Bus pass", 450, "Transport"), ("Coffee", 90, "Food"),
        ("Online headphones", 1499, "Shopping"), ("Mobile recharge", 299, "Bills"),
        ("Notebook and pens", 220, "Education"), ("Movie ticket", 350, "Entertainment"),
        ("Groceries", 1250, "Food"), ("Auto ride", 180, "Transport"), ("Pharmacy", 240, "Health"),
        ("Late night food delivery", 680, "Food"), ("Subscription", 199, "Entertainment"),
        ("Sneakers", 2799, "Shopping"), ("Electricity share", 900, "Bills"),
        ("Cafe dinner", 420, "Food"), ("Cab ride", 520, "Transport")
    ]
    random.seed(12)
    for i, (desc, amount, cat) in enumerate(samples):
        d = today - timedelta(days=random.randint(0, 26))
        add_expense(d.isoformat(), desc, amount, cat, random.choice(["UPI", "Cash", "Card"]), "")
    set_budget(today.strftime("%Y-%m"), 12000)
