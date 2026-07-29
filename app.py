import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
import numpy as np
import os

# Page configuration
st.set_page_config(
    page_title="Smart Expense Tracker",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# File path
DATA_FILE = "expenses.csv"

# Initialize data
def load_data():
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
        df["Date"] = pd.to_datetime(df["Date"])
        return df
    else:
        return pd.DataFrame(columns=["Date", "Amount", "Category", "Description"])

def save_data(df):
    df.to_csv(DATA_FILE, index=False)

# Categories
CATEGORIES = [
    "Food & Dining", "Transportation", "Shopping", "Bills & Utilities",
    "Entertainment", "Healthcare", "Education", "Travel", "Others"
]

# ====================== SIDEBAR ======================
st.sidebar.title("💰 Smart Expense Tracker")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Add Expense", "View & Edit", "AI Insights", "Export Data"]
)

# ====================== LOAD DATA ======================
df = load_data()

# ====================== DASHBOARD ======================
if menu == "Dashboard":
    st.markdown('<p class="main-header">📊 Expense Dashboard</p>', unsafe_allow_html=True)

    if df.empty:
        st.info("No expenses yet. Go to **Add Expense** to start tracking!")
    else:
        # Metrics
        total_spent = df["Amount"].sum()
        this_month = df[df["Date"].dt.month == datetime.now().month]["Amount"].sum()
        avg_daily = df.groupby(df["Date"].dt.date)["Amount"].sum().mean()
        top_category = df.groupby("Category")["Amount"].sum().idxmax()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Spent", f"₹{total_spent:,.0f}")
        col2.metric("This Month", f"₹{this_month:,.0f}")
        col3.metric("Avg Daily", f"₹{avg_daily:,.0f}")
        col4.metric("Top Category", top_category)

        st.markdown("---")

        # Charts
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Spending by Category")
            cat_sum = df.groupby("Category")["Amount"].sum().reset_index()
            fig_pie = px.pie(cat_sum, values="Amount", names="Category", hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_right:
            st.subheader("Monthly Trend")
            monthly = df.groupby(df["Date"].dt.to_period("M"))["Amount"].sum().reset_index()
            monthly["Date"] = monthly["Date"].astype(str)
            fig_bar = px.bar(monthly, x="Date", y="Amount", color="Amount",
                             color_continuous_scale="Blues")
            st.plotly_chart(fig_bar, use_container_width=True)

        # Recent expenses
        st.subheader("Recent Transactions")
        st.dataframe(
            df.sort_values("Date", ascending=False).head(10).style.format({"Amount": "₹{:.2f}"}),
            use_container_width=True
        )

# ====================== ADD EXPENSE ======================
elif menu == "Add Expense":
    st.markdown('<p class="main-header">➕ Add New Expense</p>', unsafe_allow_html=True)

    with st.form("expense_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            date = st.date_input("Date", value=datetime.now())
            amount = st.number_input("Amount (₹)", min_value=1.0, step=10.0)
        with col2:
            category = st.selectbox("Category", CATEGORIES)
            description = st.text_input("Description (optional)")

        submitted = st.form_submit_button("Add Expense", use_container_width=True)

        if submitted:
            new_row = pd.DataFrame({
                "Date": [pd.to_datetime(date)],
                "Amount": [amount],
                "Category": [category],
                "Description": [description]
            })
            df = pd.concat([df, new_row], ignore_index=True)
            save_data(df)
            st.success(f"✅ Added ₹{amount} under {category}")
            st.balloons()

# ====================== VIEW & EDIT ======================
elif menu == "View & Edit":
    st.markdown('<p class="main-header">📋 All Expenses</p>', unsafe_allow_html=True)

    if df.empty:
        st.warning("No data available.")
    else:
        # Filters
        col1, col2, col3 = st.columns(3)
        with col1:
            selected_cats = st.multiselect("Filter by Category", CATEGORIES, default=CATEGORIES)
        with col2:
            min_date = st.date_input("From", value=df["Date"].min())
        with col3:
            max_date = st.date_input("To", value=df["Date"].max())

        filtered = df[
            (df["Category"].isin(selected_cats)) &
            (df["Date"] >= pd.to_datetime(min_date)) &
            (df["Date"] <= pd.to_datetime(max_date))
        ]

        st.dataframe(
            filtered.sort_values("Date", ascending=False).style.format({"Amount": "₹{:.2f}"}),
            use_container_width=True
        )

        st.markdown("---")
        st.subheader("Delete an Expense")
        if not filtered.empty:
            options = filtered.apply(
                lambda x: f"{x['Date'].date()} | ₹{x['Amount']} | {x['Category']} | {x['Description']}",
                axis=1
            ).tolist()
            to_delete = st.selectbox("Select expense to delete", options)
            if st.button("Delete Selected", type="primary"):
                idx = options.index(to_delete)
                real_idx = filtered.index[idx]
                df = df.drop(real_idx).reset_index(drop=True)
                save_data(df)
                st.success("Deleted successfully!")
                st.rerun()

# ====================== AI INSIGHTS ======================
elif menu == "AI Insights":
    st.markdown('<p class="main-header">🤖 AI Insights & Predictions</p>', unsafe_allow_html=True)

    if len(df) < 5:
        st.warning("Need at least 5 expenses for meaningful AI analysis.")
    else:
        # 1. Category insights
        st.subheader("Spending Pattern Analysis")
        cat_percent = (df.groupby("Category")["Amount"].sum() / df["Amount"].sum() * 100).round(1)
        st.write("You spend the most on:")
        for cat, pct in cat_percent.nlargest(3).items():
            st.write(f"- **{cat}**: {pct}% of total spending")

        st.markdown("---")

        # 2. Prediction
        st.subheader("📈 Next Month Spending Prediction")

        # Prepare monthly data
        monthly_data = df.groupby(df["Date"].dt.to_period("M"))["Amount"].sum().reset_index()
        monthly_data["Month_Num"] = range(len(monthly_data))

        if len(monthly_data) >= 3:
            X = monthly_data[["Month_Num"]]
            y = monthly_data["Amount"]

            model = LinearRegression()
            model.fit(X, y)

            next_month_num = len(monthly_data)
            prediction = model.predict([[next_month_num]])[0]

            st.success(f"**Predicted spending next month: ₹{prediction:,.0f}**")

            # Show trend line
            future = pd.DataFrame({
                "Month_Num": list(range(len(monthly_data) + 1)),
                "Amount": list(y) + [prediction]
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=monthly_data["Month_Num"], y=y,
                mode="lines+markers", name="Actual"
            ))
            fig.add_trace(go.Scatter(
                x=[next_month_num], y=[prediction],
                mode="markers", marker=dict(size=15, color="red"),
                name="Prediction"
            ))
            fig.update_layout(title="Spending Trend + Prediction", xaxis_title="Month Index")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Need data from at least 3 different months for prediction.")

        st.markdown("---")
        st.subheader("💡 Smart Suggestions")
        top_cat = df.groupby("Category")["Amount"].sum().idxmax()
        st.write(f"- Your highest spending is on **{top_cat}**. Consider setting a monthly budget for it.")
        if this_month := df[df["Date"].dt.month == datetime.now().month]["Amount"].sum():
            st.write(f"- You have already spent **₹{this_month:,.0f}** this month.")

# ====================== EXPORT ======================
elif menu == "Export Data":
    st.markdown('<p class="main-header">📥 Export Your Data</p>', unsafe_allow_html=True)

    if df.empty:
        st.warning("No data to export.")
    else:
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download as CSV",
            data=csv,
            file_name=f"expenses_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.dataframe(df, use_container_width=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Built with ❤️ using Streamlit + scikit-learn") 