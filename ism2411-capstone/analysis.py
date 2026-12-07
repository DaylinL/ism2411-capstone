
"""
ISM2411 Capstone — Accounts Payable Data Analysis
Author: Daylin Lineback
Date: December 6, 2026

Business Questions:
  1. Which departments spend the most?
  2. Which vendors did the company spend the most money with?
  3. Which expense categories cost the most?
  4. Which vendors and payment terms have the highest late payment rates?

AI Disclosure:
  AI was used to help organize code, troubleshoot errors, and explain
  Python concepts. The dataset analysis and findings are based on
  the accounts payable dataset.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "data/capstone_accounting.csv"

df = pd.read_csv(DATA_FILE)

print("RAW DATASET INFORMATION")
print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nColumn information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())


# ── 2. CLEAN ──────────────────────────────────────────────────

# Make a copy so the original dataset remains unchanged.
clean_df = df.copy()

# Remove exact duplicate rows because they may represent
# invoices entered more than once.
clean_df = clean_df.drop_duplicates()

# Convert Amount from text into numeric values by removing
# dollar signs and commas.
clean_df["Amount"] = (
    clean_df["Amount"]
    .astype("string")
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

clean_df["Amount"] = pd.to_numeric(
    clean_df["Amount"], errors="coerce"
)

# Convert Invoice Date into a proper date format.
# Invalid or missing dates are left as missing values.
clean_df["Invoice Date"] = pd.to_datetime(
    clean_df["Invoice Date"],
    errors="coerce",
    format="mixed"
)

# Convert Days To Pay into numeric values.
clean_df["Days To Pay"] = pd.to_numeric(
    clean_df["Days To Pay"], errors="coerce"
)

# Standardize expense category names by removing extra spaces
# and making capitalization consistent.
clean_df["Expense Category"] = (
    clean_df["Expense Category"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Correct known spelling mistakes in expense categories.
clean_df["Expense Category"] = clean_df["Expense Category"].replace({
    "sofware": "software",
    "office suplies": "office supplies"
})

# Replace impossible payment values of 9999 with missing values.
# These values appear to be placeholders rather than real
# payment times.
clean_df.loc[
    clean_df["Days To Pay"] == 9999,
    "Days To Pay"
] = float("nan")

# Fill missing department names with Unknown so that these
# invoices can still be included in department spending totals.
clean_df["Department"] = (
    clean_df["Department"].fillna("Unknown")
)

# Negative amounts are retained because they may represent
# credit memos and are meaningful accounting transactions.

print("\nDATA CLEANING RESULTS")
print("Original rows:", len(df))
print("Cleaned rows:", len(clean_df))
print("Remaining exact duplicates:", clean_df.duplicated().sum())

print("\nMissing values after cleaning:")
print(clean_df.isnull().sum())


# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Extract the number of days allowed from payment terms.
# For example, Net 30 becomes 30 allowed days.
clean_df["Allowed Days"] = pd.to_numeric(
    clean_df["Payment Terms"]
    .astype("string")
    .str.extract(r"(\d+)", expand=False),
    errors="coerce"
)

# Create a column identifying invoices paid late.
# An invoice is late when Days To Pay exceeds its allowed days.
clean_df["Late Payment"] = (
    clean_df["Days To Pay"] > clean_df["Allowed Days"]
)

# Create a separate dataset containing invoices with valid
# payment information for the late payment analysis.
payment_df = clean_df.dropna(
    subset=["Days To Pay", "Allowed Days", "Payment Terms"]
).copy()

# Exclude negative and unusually high payment times.
payment_df = payment_df[
    (payment_df["Days To Pay"] >= 0) &
    (payment_df["Days To Pay"] <= 100)
].copy()

# Recalculate late payment status after filtering.
payment_df["Late Payment"] = (
    payment_df["Days To Pay"] > payment_df["Allowed Days"]
)


# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────

print("\nDESCRIPTIVE SUMMARY")

print("\nAmount statistics:")
print(clean_df["Amount"].describe())

print("\nDays To Pay statistics:")
print(clean_df["Days To Pay"].describe())

print("\nExpense categories:")
print(clean_df["Expense Category"].value_counts())

print("\nDepartments:")
print(clean_df["Department"].value_counts())

print("\nVendors:")
print(clean_df["Vendor"].value_counts())

print("\nPayment terms:")
print(clean_df["Payment Terms"].value_counts())

print("\nTotal records after cleaning:", len(clean_df))


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which departments spend the most?

print("\nBUSINESS QUESTION 1: TOTAL SPENDING BY DEPARTMENT")

department_spending = (
    clean_df.groupby("Department")["Amount"]
    .sum()
    .sort_values(ascending=False)
)

print(department_spending)

print("\nAverage invoice amount by department:")

department_average = (
    clean_df.groupby("Department")["Amount"]
    .mean()
    .sort_values(ascending=False)
)

print(department_average)

# Create a chart showing total spending by department.
os.makedirs("charts", exist_ok=True)

plt.figure(figsize=(12, 7))

department_spending.plot(kind="barh")

plt.title("Total Spending by Department")
plt.xlabel("Total Spending ($)")
plt.ylabel("Department")
plt.tight_layout()

plt.savefig(
    "charts/spending_by_department.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which vendors did the company spend the most money with?

print("\nBUSINESS QUESTION 2: TOTAL SPENDING BY VENDOR")

vendor_spending = (
    clean_df.groupby("Vendor")["Amount"]
    .sum()
    .sort_values(ascending=False)
)

print(vendor_spending)

print("\nAverage invoice amount by vendor:")

vendor_average = (
    clean_df.groupby("Vendor")["Amount"]
    .mean()
    .sort_values(ascending=False)
)

print(vendor_average)

# Create a chart showing total spending by vendor.
plt.figure(figsize=(14, 8))

vendor_spending.plot(kind="barh")

plt.title("Total Spending by Vendor")
plt.xlabel("Total Spending ($)")
plt.ylabel("Vendor")
plt.tight_layout()

plt.savefig(
    "charts/spending_by_vendor.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ── 7. BUSINESS QUESTION 3 AND 4 ──────────────────────────────

# BUSINESS QUESTION 3:
# Which expense categories cost the most?

print("\nBUSINESS QUESTION 3: TOTAL SPENDING BY EXPENSE CATEGORY")

category_spending = (
    clean_df.groupby("Expense Category")["Amount"]
    .sum()
    .sort_values(ascending=False)
)

print(category_spending)

print("\nAverage invoice amount by expense category:")

category_average = (
    clean_df.groupby("Expense Category")["Amount"]
    .mean()
    .sort_values(ascending=False)
)

print(category_average)

# Create a chart showing total spending by expense category.
plt.figure(figsize=(12, 7))

category_spending.plot(kind="bar")

plt.title("Total Spending by Expense Category")
plt.xlabel("Expense Category")
plt.ylabel("Total Spending ($)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    "charts/spending_by_category.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# BUSINESS QUESTION 4:
# Which vendors and payment terms have the highest late payment rates?

print("\nBUSINESS QUESTION 4: LATE PAYMENT ANALYSIS")

print("Total invoices analyzed:", len(payment_df))

late_count = payment_df["Late Payment"].sum()

print("Late invoices:", late_count)

late_percentage = payment_df["Late Payment"].mean() * 100

print("Late payment percentage:", round(late_percentage, 2), "%")


# Calculate late payment rates by vendor.
print("\nLATE PAYMENTS BY VENDOR")

vendor_late = (
    payment_df.groupby("Vendor")["Late Payment"]
    .agg(["sum", "count", "mean"])
)

vendor_late["Late Percentage"] = (
    vendor_late["mean"] * 100
)

vendor_late = vendor_late.sort_values(
    "Late Percentage", ascending=False
)

print(vendor_late)


# Calculate late payment rates by payment terms.
print("\nLATE PAYMENTS BY PAYMENT TERMS")

terms_late = (
    payment_df.groupby("Payment Terms")["Late Payment"]
    .agg(["sum", "count", "mean"])
)

terms_late["Late Percentage"] = (
    terms_late["mean"] * 100
)

terms_late = terms_late.sort_values(
    "Late Percentage", ascending=False
)

print(terms_late)


# Create a chart showing late payment percentages by vendor.
plt.figure(figsize=(14, 7))

vendor_late["Late Percentage"].plot(kind="bar")

plt.title("Late Payment Percentage by Vendor")
plt.xlabel("Vendor")
plt.ylabel("Late Payments (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    "charts/late_payments_by_vendor.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# Create a chart showing late payment percentages by payment terms.
plt.figure(figsize=(9, 6))

terms_late["Late Percentage"].plot(kind="bar")

plt.title("Late Payment Percentage by Payment Terms")
plt.xlabel("Payment Terms")
plt.ylabel("Late Payments (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "charts/late_payments_by_terms.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

# Save the cleaned dataset so it can be used for future analysis.
clean_df.to_csv("data/clean_data.csv", index=False)

print("\nCAPSTONE COMPLETE")
print("Original rows:", len(df))
print("Cleaned rows:", len(clean_df))
print("Remaining duplicates:", clean_df.duplicated().sum())
print("Cleaned dataset saved to data/clean_data.csv")
print("All five charts saved to the charts folder.")
