

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn information:")
print(df.info())

print("\nMissing values per column:")
print(df.isna().sum())

print("\nNumeric summary before cleaning:")
print(df.describe())

print("\nExact duplicate rows:", df.duplicated().sum())

# DATA QUALITY OBSERVATIONS
# 1. application date contains 30 missing values, region contains 128 and credit score contains 91.
# 2. Loan amount and profit are stored as text.
# 3. There are 40 exact duplicate rows.
# 4. Industry contains inconsistent category names.
# 5. Employees has a suspicious maximum of 9,999.

# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_" , regex=False)
)

print("\nStandardized column names:")
print(df.columns.tolist())

#inspect category labels beofre changing their values
print("\nIndustry names before cleaning:")
print(df['industry'].value_counts(dropna=False))

print("\nRegion names:")
print(df['region'].value_counts(dropna=False))

print("\nLoan statuses:")
print(df["loan_status"].value_counts(dropna=False))
#Used ai because i reached an error

# Make leading/trailing spaces visible during inspection
print("\nDistinct original industry labels:")
for name in df['industry'].dropna().unique():
    print(repr(name))

# Standardize industry spaces and capitalization
df["industry"] = df["industry"].str.strip().str.lower()

print("\nIndustry names after standardization:")
print(df["industry"].value_counts(dropna=False))

# Correct the two observed spelling errors so records are grouped
df["industry"] = df["industry"].replace({
    "resturants": "restaurants",
    "constrction": "construction"
})

print("\nIndustry names after correcting spelling errors:")
print(df["industry"].value_counts(dropna=False))

#remove currency formatting
for column in ["loan_amount", "profit"]:
    df[column] = (
        df[column]
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

print("\nMoney column types:")
print(df[["loan_amount", "profit"]].dtypes)

print("\nMoney summary:")
print(df[["loan_amount", "profit"]].describe())
         
#Handle the mixed date formats foun during inspection
original_dates = df["application_date"].copy()

df["application_date"] = pd.to_datetime(
    original_dates,
    format="mixed",
    errors="coerce"
)

# Identify nonblank values
invalid_dates = original_dates.notna() & df["application_date"].isna()

print("\nInvalid date values:")
print(original_dates[invalid_dates].value_counts())

print("\nTotal missing or invalid dates:")
print(df["application_date"].isna().sum())

print("\nConverted dates examples:")
print(df["application_date"].head())

# Inspect suspicious employee counts
print("\nRows with 9,999 employees:")
print(
    df.loc[
    df["employees"] == 9999, 
    ["loan_id", "industry", "employees", "loan_amount"]
    ]
)
print("\nNumber of rows with 9,999 employees:")
print((df["employees"] == 9999).sum())

print("\nTen largest distinct employee counts:")
print(df["employees"].drop_duplicates().nlargest(10))

# Remove repeated records so the same loan is not counted again

rows_before = len(df)
df = df.drop_duplicates().copy()

print("\nDuplicate rows removed:", rows_before - len(df))
print("Remaining rows:", len(df))
print("Duplicates remaining:", df.duplicated().sum())

rows_before = len(df)

# Exclude records missing firelds required for analysis
df = df.dropna(
    subset=["application_date", "region", "credit_score"]
).copy()

# Exclude records with suspicious employee counts
df = df.loc[df["employees"] != 9999].copy()

print("\nAdditional rows excluded:", rows_before - len(df))
print("Clean shape:", df.shape)

print("\nRemaining missing values")
print(df.isnull().sum())

print("\nRemaining employee counts of 9,999:")
print((df["employees"] == 9999).sum())

# save the cleaned data to a new CSV file
df.to_csv("data/clean_data.csv", index=False)
print("\nCleaned data saved to 'data/clean_data.csv'.")

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Extract calendar periods for possible time based analysis
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

print("\nDerived columns preview:")
print(df[["application_date", "month", "quarter"]].head())

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
#summarize numeric columns measurments after cleaning
# Loan ID is an identifier so exlude it from the statistics 
summary_columns = [
    "loan_amount",
    "interest_rate",
    "term_months",
    "credit_score",
    "employees",
    "profit"
]

#Error i used ai to help find the problem
print("\nDescriptive statistics - cleaned data:")
print(df[summary_columns].describe().round(2))

print("\nFinal dataset shape:", df.shape)

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which industires make the bank money, and which lose it?

industry_profit = df.groupby("industry")["profit"].sum()
print("\nProfit by industry:")
print(industry_profit)

# display total profit by industry using a bar chart

chart_data = industry_profit.sort_values()

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(chart_data.index, chart_data.values)
ax.axvline(0, color="black", linewidth=1)

ax.set_title("Total profit by Industry")
ax.set_xlabel("Total Profit ($)")
ax.set_ylabel("Industry")

#showing full dollar amounts
ax.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda value, position: f"${value:,.0f}")
)
fig.tight_layout()

# Save beofre displaying the chart
fig.savefig(
    "charts/profit_by_industry.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Did the total amount loaned grow or decline quarter over quarter?
# Which quarter had the steepest percentage change?

quarterly_loans = df.groupby(
    df["application_date"].dt.to_period("Q")
)["loan_amount"].sum().sort_index()

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    quarterly_loans.index.astype(str),
    quarterly_loans.values,
    marker="o",
    linewidth=2
)
ax.set_title("Total Amount Loaned by Quater")
ax.set_xlabel("Quater")
ax.set_ylabel("Total Amount Loaned ($)")

ax.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda value, position: f"${value:,.0f}")
)

ax.grid(axis="y", alpha=.3)
fig.tight_layout()

fig.savefig(
    "charts/quarterly_lending.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# “Are there industries with a disproportionately high percentage of loss-making loans (negative profit)?”
# Flag negative profit loans
df["loss_making"] = df["profit"] < 0

#the mean of true/false values gives the proportion that are true
industry_loss_rate = (
    df.groupby("industry")["loss_making"].mean() * 100
)

portfolio_loss_rate = df["loss_making"].mean() * 100

# include loan counts to show the size of each industry group
loss_summary = pd.DataFrame({
    "loan_count": df.groupby("industry").size(),
    "loss_rate_percent": industry_loss_rate
})

# Compare rates in percentage points.
loss_summary["difference_from_portfolio_pp"] = (
    industry_loss_rate - portfolio_loss_rate
)

print(f"\nPortfolio loss making loan rate: {portfolio_loss_rate:.2f}%")
print("\nLoss making loans by industry:")
print(
    loss_summary
    .sort_values("loss_rate_percent", ascending=False)
    .round(2)
)

# Compare industry loss rates with the overall portfolio rate.
chart_data = industry_loss_rate.sort_values()

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(chart_data.index, chart_data.values)

ax.axvline(
    portfolio_loss_rate,
    color="red",
    linestyle="--",
    label=f"Portfolio rate: {portfolio_loss_rate:.2f}%"
)

ax.set_title("Percentage of Loss-Making Loans by Industry")
ax.set_xlabel("Loss-Making Loans (%)")
ax.set_ylabel("Industry")
ax.set_xlim(0, 100)
ax.legend()

fig.tight_layout()

fig.savefig(
    "charts/loss_rate_by_industry.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")