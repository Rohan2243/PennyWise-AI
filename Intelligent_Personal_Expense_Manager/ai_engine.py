
import re
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "category_model.joblib"
)


# ==================================================
# 2. TRAINING DATA FOR EXPENSE CATEGORIZATION
# ==================================================

TRAINING = {
    "Food": [
        "lunch", "dinner", "breakfast", "restaurant",
        "cafe", "coffee", "tea", "pizza", "burger",
        "groceries", "food delivery", "snacks",
        "canteen", "swiggy", "zomato"
    ],

    "Transport": [
        "bus", "metro", "train", "auto ride", "cab",
        "uber", "ola", "fuel", "petrol", "parking",
        "taxi", "transport"
    ],

    "Shopping": [
        "shirt", "shoes", "headphones", "online shopping",
        "amazon", "flipkart", "clothes", "bag",
        "watch", "shopping"
    ],

    "Bills": [
        "electricity", "mobile recharge", "internet bill",
        "water bill", "phone bill", "subscription",
        "wifi", "gas bill"
    ],

    "Health": [
        "medicine", "doctor", "pharmacy", "hospital",
        "clinic", "medical", "health checkup"
    ],

    "Education": [
        "book", "notebook", "pen", "course fee",
        "college fee", "stationery", "exam fee",
        "tuition", "education"
    ],

    "Entertainment": [
        "movie", "netflix", "game", "concert",
        "music", "ott", "cinema", "event",
        "entertainment"
    ],

    "Housing": [
        "rent", "hostel", "maintenance",
        "room", "house", "accommodation"
    ],

    "Travel": [
        "hotel", "flight", "trip", "tour",
        "holiday", "booking", "travel"
    ],

    "Personal care": [
        "salon", "haircut", "shampoo",
        "skincare", "personal care", "beauty"
    ],

    "Other": [
        "miscellaneous", "other", "fee",
        "payment", "transfer"
    ]
}


# ==================================================
# 3. TRAIN THE CATEGORY CLASSIFICATION MODEL
# ==================================================

def train_category_model():

    texts = []
    labels = []

    for category, phrases in TRAINING.items():

        for phrase in phrases:

            texts.append(phrase)
            labels.append(category)

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                lowercase=True,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced"
            )
        )
    ])

    model.fit(texts, labels)

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    return model


# ==================================================
# 4. EXPENSE AI CLASS
# ==================================================

class ExpenseAI:

    def __init__(self):

        if MODEL_PATH.exists():

            try:

                self.model = joblib.load(
                    MODEL_PATH
                )

            except Exception:

                self.model = train_category_model()

        else:

            self.model = train_category_model()


    # ------------------------------------------------
    # Predict expense category
    # ------------------------------------------------

    def predict_category(self, description):

        description = str(
            description
        ).strip()

        if not description:

            return "Other"

        return self.model.predict(
            [description]
        )[0]


    # ------------------------------------------------
    # Predict category with confidence
    # ------------------------------------------------

    def category_confidence(self, description):

        description = str(
            description
        ).strip()

        if not description:

            return "Other", 0.0

        probabilities = self.model.predict_proba(
            [description]
        )[0]

        index = int(
            np.argmax(probabilities)
        )

        return (
            self.model.classes_[index],
            float(probabilities[index])
        )


    # ------------------------------------------------
    # Detect unusual transactions
    # ------------------------------------------------

    def find_anomalies(self, expenses):

        if expenses.empty:

            return pd.DataFrame()

        df = expenses.copy()

        df["amount"] = pd.to_numeric(
            df["amount"],
            errors="coerce"
        )

        df = df[
            df["amount"].notna()
            & (df["amount"] > 0)
        ].copy()

        if len(df) < 8:

            return pd.DataFrame()

        df["anomaly_flag"] = 1
        df["anomaly_reason"] = ""

        # Logarithms reduce the effect of very large values.
        df["_log_amount"] = np.log1p(
            df["amount"]
        )

        # --------------------------------------------
        # Detect outliers using robust statistics
        # --------------------------------------------

        def find_group_outliers(group):

            values = group["_log_amount"]

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            iqr = q3 - q1

            median_amount = group["amount"].median()

            # A transaction must be substantially larger
            # than the typical transaction.
            minimum_amount = max(
                median_amount * 2.5,
                median_amount + 100
            )

            if iqr > 0:

                upper_limit = q3 + 1.5 * iqr

                upper_limit_amount = np.expm1(
                    upper_limit
                )

                threshold = max(
                    minimum_amount,
                    upper_limit_amount
                )

            else:

                threshold = max(
                    minimum_amount,
                    median_amount * 3
                )

            flags = (
                group["amount"] > threshold
            )

            return flags, threshold


        # --------------------------------------------
        # Use category-specific spending patterns
        # --------------------------------------------

        if "category" in df.columns:

            for category, group in df.groupby(
                "category",
                dropna=False
            ):

                # Small groups are not reliable enough
                # for category-specific detection.
                if len(group) < 8:

                    continue

                flags, threshold = find_group_outliers(
                    group
                )

                df.loc[
                    group.index[flags],
                    "anomaly_flag"
                ] = -1

                df.loc[
                    group.index[flags],
                    "anomaly_reason"
                ] = (
                    "Unusually high amount for "
                    f"{category} (above ₹{threshold:,.0f})"
                )

        # --------------------------------------------
        # Use overall spending patterns as fallback
        # --------------------------------------------

        if (
            df["anomaly_flag"] == -1
        ).sum() == 0:

            flags, threshold = find_group_outliers(
                df
            )

            df.loc[
                df.index[flags],
                "anomaly_flag"
            ] = -1

            df.loc[
                df.index[flags],
                "anomaly_reason"
            ] = (
                "Unusually high amount compared "
                f"with your spending history "
                f"(above ₹{threshold:,.0f})"
            )

        # --------------------------------------------
        # Return flagged transactions
        # --------------------------------------------

        anomalies = df[
            df["anomaly_flag"] == -1
        ].copy()

        anomalies = anomalies.drop(
            columns=["_log_amount"],
            errors="ignore"
        )

        return anomalies.sort_values(
            "amount",
            ascending=False
        )


# ==================================================
# 5. CLEAN EXPENSE DATA
# ==================================================

def clean_expenses(expenses):

    if expenses is None or expenses.empty:

        return pd.DataFrame(
            columns=[
                "date",
                "description",
                "amount",
                "category"
            ]
        )

    df = expenses.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["amount"] = pd.to_numeric(
        df["amount"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "amount"]
    )

    df = df[
        df["amount"] > 0
    ].copy()

    if "category" not in df.columns:

        df["category"] = "Other"

    df["category"] = (
        df["category"]
        .fillna("Other")
        .astype(str)
    )

    if "description" not in df.columns:

        df["description"] = ""

    return df


# ==================================================
# 6. MONTHLY SPENDING FORECAST
# ==================================================

def make_monthly_forecast(expenses, budget):

    df = clean_expenses(
        expenses
    )

    if df.empty:

        return None

    now = pd.Timestamp.today()

    month = df[
        (df["date"].dt.year == now.year)
        & (df["date"].dt.month == now.month)
    ]

    if month.empty:

        return None

    spent = float(
        month["amount"].sum()
    )

    if spent <= 0:

        return None

    days_elapsed = now.day
    days_in_month = now.days_in_month

    days_remaining = (
        days_in_month - days_elapsed
    )

    # --------------------------------------------
    # Avoid unreliable predictions early in month
    # --------------------------------------------

    if days_elapsed < 7:

        return {
            "forecast": None,
            "forecast_text": (
                "There is not enough spending history "
                "for a reliable monthly prediction yet. "
                f"You have spent ₹{spent:,.0f} so far. "
                "Check again after the first seven days."
            )
        }

    # --------------------------------------------
    # Calculate spending pace
    # --------------------------------------------

    average_daily_spending = (
        spent / days_elapsed
    )

    forecast = (
        spent
        + average_daily_spending * days_remaining
    )

    forecast = float(
        max(spent, forecast)
    )

    # --------------------------------------------
    # Compare against budget
    # --------------------------------------------

    if budget and budget > 0:

        difference = forecast - budget

        if difference > 0:

            text = (
                f"₹{forecast:,.0f}, likely to exceed "
                f"your ₹{budget:,.0f} budget by "
                f"about ₹{difference:,.0f}."
            )

        else:

            text = (
                f"₹{forecast:,.0f}, projected to stay "
                f"within your ₹{budget:,.0f} budget."
            )

    else:

        text = (
            f"₹{forecast:,.0f} based on your "
            "average daily spending."
        )

    return {
        "forecast": forecast,
        "forecast_text": text
    }


# ==================================================
# 7. AI FINANCE AGENT
# ==================================================

def agent_insights(
    expenses,
    budget,
    question=""
):

    df = clean_expenses(
        expenses
    )

    question = str(
        question or ""
    ).strip()

    now = pd.Timestamp.today()

    # --------------------------------------------
    # Handle empty expense history
    # --------------------------------------------

    if df.empty:

        return (
            "### Your PennyWise AI Finance Agent\n\n"
            "I don't have enough expense data to analyze "
            "your finances yet.\n\n"
            "Add some expenses or import your CSV file, "
            "then ask me a question about your spending."
        )

    # --------------------------------------------
    # Current-month expenses
    # --------------------------------------------

    month = df[
        (df["date"].dt.year == now.year)
        & (df["date"].dt.month == now.month)
    ].copy()

    total = float(
        month["amount"].sum()
    )

    budget = float(
        budget or 0
    )

    remaining = budget - total

    percentage_used = (
        total / budget * 100
        if budget > 0
        else 0
    )

    # --------------------------------------------
    # Category spending
    # --------------------------------------------

    categories = month.groupby(
        "category"
    )["amount"].sum().sort_values(
        ascending=False
    )

    top_category = (
        categories.index[0]
        if not categories.empty
        else None
    )

    top_amount = (
        float(categories.iloc[0])
        if not categories.empty
        else 0
    )

    # --------------------------------------------
    # Forecast
    # --------------------------------------------

    forecast = make_monthly_forecast(
        df,
        budget
    )

    # --------------------------------------------
    # Anomaly detection
    # --------------------------------------------

    anomaly_ai = ExpenseAI()

    anomalies = anomaly_ai.find_anomalies(
        month
    )

    # --------------------------------------------
    # General financial summary
    # --------------------------------------------

    summary = [
        "### Your PennyWise AI Finance Agent",
        f"**Month-to-date spending:** ₹{total:,.0f}"
    ]

    if budget > 0:

        summary.append(
            f"**Monthly budget:** ₹{budget:,.0f}"
        )

        summary.append(
            f"**Budget remaining:** ₹{remaining:,.0f}"
        )

        summary.append(
            f"**Budget used:** {percentage_used:.1f}%"
        )

    else:

        summary.append(
            "**Monthly budget:** Not set"
        )

    if forecast:

        summary.append(
            f"**Month-end forecast:** "
            f"{forecast['forecast_text']}"
        )

    if top_category:

        summary.append(
            f"**Highest spending category:** "
            f"{top_category} (₹{top_amount:,.0f})"
        )

    summary.append(
        f"**Unusual transactions detected:** "
        f"{len(anomalies)}"
    )

    # --------------------------------------------
    # Question classification
    # --------------------------------------------

    q = question.lower()

    def contains_any(words):

        return any(
            re.search(
                r"\b" + re.escape(word) + r"\b",
                q
            )
            for word in words
        )

    # --------------------------------------------
    # Budget questions
    # --------------------------------------------

    if contains_any([
        "budget",
        "exceed",
        "overspend",
        "over",
        "track",
        "afford"
    ]):

        lines = [
            "### Budget Analysis",
            f"You have spent ₹{total:,.0f} "
            "so far this month."
        ]

        if budget <= 0:

            lines.append(
                "You have not set a monthly budget. "
                "Set one in the Budgets section "
                "to calculate your budget risk."
            )

        else:

            lines.append(
                f"Your budget is ₹{budget:,.0f}."
            )

            if remaining < 0:

                lines.append(
                    f"You are currently ₹{abs(remaining):,.0f} "
                    "over budget."
                )

            else:

                lines.append(
                    f"You have ₹{remaining:,.0f} remaining."
                )

            if forecast and forecast["forecast"] is not None:

                predicted = forecast["forecast"]

                lines.append(
                    f"At your current spending pace, "
                    f"you may spend ₹{predicted:,.0f} "
                    "by month-end."
                )

                if predicted > budget:

                    lines.append(
                        "Your current spending pace is "
                        "above your monthly budget."
                    )

                else:

                    lines.append(
                        "Your current spending pace is "
                        "within your monthly budget."
                    )

            else:

                lines.append(
                    "There is not enough current-month "
                    "history for a reliable forecast yet."
                )

        return "\n\n".join(lines)

    # --------------------------------------------
    # Savings questions
    # --------------------------------------------

    if contains_any([
        "save",
        "saving",
        "reduce",
        "cut",
        "less",
        "spend less",
        "improve"
    ]):

        lines = [
            "### Your Savings Plan"
        ]

        if categories.empty:

            lines.append(
                "There is not enough spending data "
                "this month to identify a category to reduce."
            )

        else:

            top_three = categories.head(3)

            lines.append(
                "Your highest spending categories are:"
            )

            for category, amount in top_three.items():

                lines.append(
                    f"- {category}: ₹{amount:,.0f}"
                )

            if top_category:

                target = top_amount * 0.10

                lines.append(
                    f"Reducing {top_category} spending "
                    f"by 10% would save approximately "
                    f"₹{target:,.0f} based on this month's "
                    "recorded spending."
                )

        if budget > 0 and remaining < 0:

            lines.append(
                "You are currently over budget. "
                "Review discretionary purchases and "
                "recurring payments before making "
                "additional non-essential purchases."
            )

        elif budget > 0 and percentage_used >= 75:

            lines.append(
                "You have used at least 75% of your budget. "
                "Consider setting a daily limit for "
                "optional spending."
            )

        else:

            lines.append(
                "Review recurring subscriptions and "
                "compare prices before non-essential purchases."
            )

        return "\n\n".join(lines)

    # --------------------------------------------
    # Category questions
    # --------------------------------------------

    if contains_any([
        "category",
        "categories",
        "where",
        "highest",
        "most",
        "spent on",
        "spending on"
    ]):

        if categories.empty:

            return (
                "There are no recorded expenses "
                "for this month yet."
            )

        lines = [
            "### Spending by Category",
            "Your spending this month is:"
        ]

        for category, amount in categories.items():

            share = (
                amount / total * 100
                if total > 0
                else 0
            )

            lines.append(
                f"- {category}: ₹{amount:,.0f} "
                f"({share:.1f}% of spending)"
            )

        lines.append(
            f"Your highest spending category is "
            f"{top_category}, at ₹{top_amount:,.0f}."
        )

        return "\n\n".join(lines)

    # --------------------------------------------
    # Unusual transaction questions
    # --------------------------------------------

    if contains_any([
        "unusual",
        "anomal",
        "suspicious",
        "abnormal",
        "transaction"
    ]):

        lines = [
            "### Unusual Spending Analysis"
        ]

        if anomalies.empty:

            lines.append(
                "No unusually large transactions were "
                "detected in your current-month records."
            )

        else:

            lines.append(
                f"I found {len(anomalies)} transactions "
                "that are unusually large compared "
                "with your spending history."
            )

            for _, row in anomalies.head(5).iterrows():

                description = str(
                    row.get(
                        "description",
                        "Expense"
                    )
                )

                category = str(
                    row.get(
                        "category",
                        "Other"
                    )
                )

                amount = float(
                    row["amount"]
                )

                lines.append(
                    f"- {row['date'].strftime('%d %b %Y')}: "
                    f"{description} ({category}) — "
                    f"₹{amount:,.0f}"
                )

            lines.append(
                "These are spending alerts, not proof of fraud. "
                "Review the transactions to confirm whether "
                "they are correct."
            )

        return "\n\n".join(lines)

    # --------------------------------------------
    # Forecast questions
    # --------------------------------------------

    if contains_any([
        "forecast",
        "predict",
        "prediction",
        "month end",
        "end of month"
    ]):

        lines = [
            "### Monthly Spending Forecast"
        ]

        if forecast is None:

            lines.append(
                "There is no current-month spending "
                "available for a forecast."
            )

        elif forecast["forecast"] is None:

            lines.append(
                forecast["forecast_text"]
            )

        else:

            lines.append(
                f"Your estimated month-end spending "
                f"is ₹{forecast['forecast']:,.0f}."
            )

            lines.append(
                forecast["forecast_text"]
            )

        return "\n\n".join(lines)

    # --------------------------------------------
    # Specific category questions
    # --------------------------------------------

    matched_categories = [
        category
        for category in categories.index
        if str(category).lower() in q
    ]

    if matched_categories:

        category = matched_categories[0]

        amount = float(
            categories[category]
        )

        share = (
            amount / total * 100
            if total > 0
            else 0
        )

        return (
            f"### {category} Spending\n\n"
            f"You have spent ₹{amount:,.0f} "
            f"on {category} this month.\n\n"
            f"This represents {share:.1f}% "
            "of your recorded spending."
        )

    # --------------------------------------------
    # General finance questions
    # --------------------------------------------

    if contains_any([
        "summary",
        "overview",
        "report",
        "analyze",
        "analysis"
    ]):

        return "\n\n".join(summary)

    # --------------------------------------------
    # Default response
    # --------------------------------------------

    return (
        "### PennyWise AI\n\n"
        "I can help you understand your recorded finances.\n\n"
        "Try asking:\n"
        "- Am I on track this month?\n"
        "- How can I save money?\n"
        "- Which category has the highest spending?\n"
        "- Are any transactions unusual?\n"
        "- Predict my month-end spending."
    )
