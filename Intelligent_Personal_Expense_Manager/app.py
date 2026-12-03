
import streamlit as st
import pandas as pd
import plotly.express as px

from datetime import date, datetime

from database import (
    init_db,
    add_expense,
    get_expenses,
    delete_expense,
    get_budget,
    set_budget,
)

from ai_engine import (
    ExpenseAI,
    make_monthly_forecast,
    agent_insights,
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="PennyWise AI",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded"
)

init_db()

ai = ExpenseAI()


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>

    /* Main application background */

    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* Dashboard header */

    .hero {
        padding: 28px;
        border-radius: 18px;
        background: linear-gradient(
            120deg,
            #101e3d,
            #225b83
        );
        border: 1px solid #334155;
        margin-bottom: 24px;
    }

    .hero h1 {
        color: #ffffff !important;
        font-size: 34px;
        margin: 0;
    }

    .hero p {
        color: #dbeafe !important;
        font-size: 16px;
        margin-top: 10px;
        margin-bottom: 0;
    }

    /* Native Streamlit metric cards */

    [data-testid="stMetric"] {
        background: #1e293b !important;
        border: 1px solid #475569 !important;
        border-radius: 16px !important;
        padding: 18px !important;
        min-height: 125px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }

    /* Metric labels */

    [data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
        font-size: 15px !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricLabel"] p {
        color: #cbd5e1 !important;
    }

    /* Metric values */

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 28px !important;
        font-weight: 800 !important;
        visibility: visible !important;
        opacity: 1 !important;
    }

    [data-testid="stMetricValue"] div {
        color: #ffffff !important;
        visibility: visible !important;
        opacity: 1 !important;
    }

    /* Metric comparison text */

    [data-testid="stMetricDelta"] {
        color: #cbd5e1 !important;
    }

    /* Sidebar */

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    /* Sidebar text */

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #f8fafc !important;
    }

    /* Buttons */

    .stButton button {
        border-radius: 10px;
        font-weight: 600;
    }

    /* Input fields */

    input,
    textarea {
        color: #0f172a !important;
    }

    /* Dataframes */

    [data-testid="stDataFrame"] {
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 3. HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <h1>💸 PennyWise AI</h1>
        <p>
            Your intelligent personal finance companion.
            Track, predict, and improve your spending.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 4. LOAD EXPENSE DATA
# ==================================================

expenses = get_expenses()

if not expenses.empty:

    expenses["date"] = pd.to_datetime(
        expenses["date"],
        errors="coerce"
    ).dt.date

    expenses["amount"] = pd.to_numeric(
        expenses["amount"],
        errors="coerce"
    ).fillna(0)

    expenses = expenses.dropna(
        subset=["date"]
    )


# ==================================================
# 5. DASHBOARD SUMMARY
# ==================================================

today = date.today()

current_month = today.strftime("%Y-%m")

if not expenses.empty:

    this_month = expenses[
        expenses["date"].apply(
            lambda d: (
                d.year == today.year
                and d.month == today.month
            )
        )
    ]

else:

    this_month = pd.DataFrame()

month_total = (
    float(this_month["amount"].sum())
    if not this_month.empty
    else 0.0
)

budget = get_budget(current_month)

remaining = budget - month_total

percentage_used = (
    month_total / budget * 100
    if budget > 0
    else 0
)


# ==================================================
# 6. DASHBOARD METRIC CARDS
# ==================================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        label="Spent This Month",
        value=f"₹{month_total:,.0f}"
    )

with col2:

    st.metric(
        label="Monthly Budget",
        value=f"₹{budget:,.0f}" if budget > 0 else "Not Set"
    )

with col3:

    st.metric(
        label="Budget Remaining",
        value=f"₹{remaining:,.0f}" if budget > 0 else "—"
    )

with col4:

    st.metric(
        label="Budget Used",
        value=f"{percentage_used:.1f}%" if budget > 0 else "—"
    )


# ==================================================
# 7. BUDGET WARNINGS
# ==================================================

if budget > 0 and remaining < 0:

    st.error(
        f"You are ₹{abs(remaining):,.0f} "
        f"over your monthly budget."
    )

elif budget > 0 and percentage_used >= 80:

    st.warning(
        f"You have used {percentage_used:.1f}% "
        f"of your monthly budget."
    )


# ==================================================
# 8. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.title("PennyWise AI")

    st.caption(
        "Intelligent Personal Expense Manager"
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Add Expense",
            "AI Finance Agent",
            "Budgets",
            "Expense History",
            "Import / Export"
        ]
    )

    st.divider()

    st.caption(
        "Your expenses are stored locally "
        "in a SQLite database."
    )

    st.caption(
        "AI models run locally."
    )


# ==================================================
# 9. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.subheader("Spending Overview")

    if expenses.empty:

        st.info(
            "No expenses available. "
            "Add expenses or load sample data."
        )

        if st.button(
            "Load Sample Expenses",
            type="primary"
        ):

            from database import seed_demo_data

            seed_demo_data()

            st.rerun()

    else:

        left, right = st.columns([1.4, 1])

        # ------------------------------------------
        # DAILY SPENDING CHART
        # ------------------------------------------

        with left:

            daily = this_month.groupby(
                "date",
                as_index=False
            )["amount"].sum()

            if not daily.empty:

                fig = px.area(
                    daily,
                    x="date",
                    y="amount",
                    title="Daily Spending This Month",
                    markers=True,
                    color_discrete_sequence=["#38bdf8"]
                )

                fig.update_layout(
                    paper_bgcolor="#0f172a",
                    plot_bgcolor="#0f172a",
                    font_color="#f8fafc",
                    margin=dict(
                        l=8,
                        r=8,
                        t=45,
                        b=8
                    ),
                    yaxis_title="Amount (₹)",
                    xaxis_title=""
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        # ------------------------------------------
        # CATEGORY SPENDING CHART
        # ------------------------------------------

        with right:

            categories = this_month.groupby(
                "category",
                as_index=False
            )["amount"].sum()

            if not categories.empty:

                fig = px.pie(
                    categories,
                    names="category",
                    values="amount",
                    hole=0.55,
                    title="Spending by Category"
                )

                fig.update_layout(
                    paper_bgcolor="#0f172a",
                    font_color="#f8fafc",
                    margin=dict(
                        l=8,
                        r=8,
                        t=45,
                        b=8
                    ),
                    legend=dict(
                        font=dict(color="#f8fafc")
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        # ------------------------------------------
        # AI BUDGET FORECAST
        # ------------------------------------------

        forecast = make_monthly_forecast(
            expenses,
            budget
        )

        if forecast:

            st.info(
                f"AI Month-End Forecast: "
                f"{forecast['forecast_text']}"
            )

        # ------------------------------------------
        # ANOMALY DETECTION
        # ------------------------------------------

        anomalies = ai.find_anomalies(
            expenses
        )

        if not anomalies.empty:

            st.subheader("Unusual Spending Alerts")

            st.dataframe(
                anomalies[
                    [
                        "date",
                        "description",
                        "category",
                        "amount",
                        "anomaly_reason"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )


# ==================================================
# 10. ADD EXPENSE
# ==================================================

elif page == "Add Expense":

    st.subheader("Add a New Expense")

    with st.form(
        "expense_form",
        clear_on_submit=True
    ):

        col1, col2 = st.columns(2)

        with col1:

            description = st.text_input(
                "Description",
                placeholder="Example: Campus lunch"
            )

        with col2:

            amount = st.number_input(
                "Amount (₹)",
                min_value=0.01,
                step=10.0
            )

        col3, col4 = st.columns(2)

        with col3:

            expense_date = st.date_input(
                "Expense Date",
                value=today
            )

        with col4:

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "UPI",
                    "Cash",
                    "Card",
                    "Net banking",
                    "Other"
                ]
            )

        category_choice = st.selectbox(
            "Category",
            [
                "Auto-detect",
                "Food",
                "Transport",
                "Shopping",
                "Bills",
                "Health",
                "Education",
                "Entertainment",
                "Housing",
                "Travel",
                "Personal care",
                "Other"
            ]
        )

        note = st.text_input(
            "Optional Note"
        )

        submitted = st.form_submit_button(
            "Save Expense",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not description.strip():

            st.error(
                "Please enter an expense description."
            )

        else:

            predicted_category = ai.predict_category(
                description
            )

            if category_choice == "Auto-detect":

                category = predicted_category

            else:

                category = category_choice

            add_expense(
                expense_date.isoformat(),
                description.strip(),
                float(amount),
                category,
                payment_method,
                note.strip()
            )

            st.success(
                f"Expense saved under {category}."
            )

            st.rerun()


# ==================================================
# 11. AI FINANCE AGENT
# ==================================================

elif page == "AI Finance Agent":

    st.subheader("AI Finance Agent")

    st.write(
        "Ask the AI agent about your spending, "
        "budget risk, unusual transactions, "
        "or practical ways to save money."
    )

    prompt = st.text_area(
        "Your Question",
        placeholder=(
            "Example: Am I on track this month? "
            "What should I reduce?"
        ),
        height=100
    )

    if st.button(
        "Analyze My Finances",
        type="primary"
    ):

        response = agent_insights(
            expenses,
            budget,
            prompt
        )

        st.markdown(response)

    st.divider()

    st.markdown("### Quick Analysis")

    if st.button(
        "Generate My Spending Report"
    ):

        response = agent_insights(
            expenses,
            budget,
            "Give me a concise monthly spending report "
            "with actionable suggestions."
        )

        st.markdown(response)


# ==================================================
# 12. BUDGET MANAGEMENT
# ==================================================

elif page == "Budgets":

    st.subheader("Monthly Budget")

    selected_month = st.text_input(
        "Budget Month (YYYY-MM)",
        value=current_month
    )

    current_budget = get_budget(
        selected_month
    )

    new_budget = st.number_input(
        "Monthly Budget (₹)",
        min_value=0.0,
        value=float(current_budget),
        step=500.0
    )

    if st.button(
        "Save Budget",
        type="primary"
    ):

        try:

            datetime.strptime(
                selected_month,
                "%Y-%m"
            )

            set_budget(
                selected_month,
                new_budget
            )

            st.success(
                "Monthly budget saved successfully."
            )

            st.rerun()

        except ValueError:

            st.error(
                "Please enter the month in YYYY-MM format."
            )


# ==================================================
# 13. EXPENSE HISTORY
# ==================================================

elif page == "Expense History":

    st.subheader("Expense History")

    if expenses.empty:

        st.info(
            "No expenses recorded yet."
        )

    else:

        search = st.text_input(
            "Search Description or Category"
        )

        filtered = expenses.copy()

        if search:

            mask = (
                filtered["description"].str.contains(
                    search,
                    case=False,
                    na=False
                )
                |
                filtered["category"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            )

            filtered = filtered[mask]

        st.dataframe(
            filtered.sort_values(
                "date",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        expense_ids = filtered["id"].tolist()

        if expense_ids:

            delete_id = st.selectbox(
                "Select Expense ID to Delete",
                expense_ids
            )

            if st.button(
                "Delete Selected Expense"
            ):

                delete_expense(
                    int(delete_id)
                )

                st.success(
                    "Expense deleted successfully."
                )

                st.rerun()


# ==================================================
# 14. IMPORT / EXPORT
# ==================================================

elif page == "Import / Export":

    st.subheader("Import and Export Expenses")

    st.write(
        "Import a CSV file containing your expense records."
    )

    st.markdown(
        """
        **Required columns:** `date`, `description`, `amount`

        **Optional columns:** `category`, `payment_method`, `note`
        """
    )

    uploaded_file = st.file_uploader(
        "Upload Expenses CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        if st.button(
            "Import CSV",
            type="primary"
        ):

            try:

                df = pd.read_csv(
                    uploaded_file
                )

                required_columns = {
                    "date",
                    "description",
                    "amount"
                }

                if not required_columns.issubset(
                    df.columns
                ):

                    missing = (
                        required_columns
                        - set(df.columns)
                    )

                    st.error(
                        f"Missing required columns: "
                        f"{', '.join(sorted(missing))}"
                    )

                else:

                    imported_count = 0

                    for _, row in df.iterrows():

                        description = str(
                            row["description"]
                        )

                        category = row.get(
                            "category",
                            None
                        )

                        if (
                            pd.isna(category)
                            or not str(category).strip()
                        ):

                            category = ai.predict_category(
                                description
                            )

                        payment_method = row.get(
                            "payment_method",
                            "Other"
                        )

                        note = row.get(
                            "note",
                            ""
                        )

                        if pd.isna(payment_method):
                            payment_method = "Other"

                        if pd.isna(note):
                            note = ""

                        add_expense(
                            str(row["date"])[:10],
                            description,
                            float(row["amount"]),
                            str(category),
                            str(payment_method),
                            str(note)
                        )

                        imported_count += 1

                    st.success(
                        f"Successfully imported "
                        f"{imported_count} expenses."
                    )

                    st.rerun()

            except Exception as exc:

                st.error(
                    f"Could not import CSV: {exc}"
                )

    # ------------------------------------------
    # EXPORT EXPENSE DATA
    # ------------------------------------------

    st.divider()

    st.subheader("Download Expense Data")

    if not expenses.empty:

        csv_data = expenses.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download All Expenses as CSV",
            data=csv_data,
            file_name="pennywise_expenses.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.info(
            "No expense data available for export."
        )
