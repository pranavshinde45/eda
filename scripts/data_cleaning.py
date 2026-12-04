"""Pandas cleaning baseline extracted from the supplied capstone notebook.
Not the original Databricks script; see README for policy differences.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data/raw/ecommerce-transactions-raw.csv", low_memory=False)

# Remove duplicate transactions.
df.drop_duplicates(inplace=True)

df.dropna(subset=['transaction_id'], inplace=True)

df = df[~df.duplicated('transaction_id', keep=False)].copy()

# Handle invalid user IDs
df['user_id'] = pd.to_numeric(df['user_id'], errors='coerce')

df.loc[df['user_id'] <= 0, 'user_id'] = np.nan

# Standardize categorical columns.
for col in df.select_dtypes(include=['object', 'string']):
    df[col] = df[col].str.strip().str.lower()

# Handle missing product prices.
df['product_price'] = pd.to_numeric(
    df['product_price'], errors='coerce'
)

df.loc[df['product_price'] <= 0, 'product_price'] = np.nan

df['product_price'] = df['product_price'].fillna(
    df.groupby('product_category')['product_price'].transform('median')
)

# Handle invalid discounts.
df['discount_percent'] = pd.to_numeric(
    df['discount_percent'], errors='coerce'
)

df.loc[~df['discount_percent'].between(0, 100),
       'discount_percent'] = np.nan

df['discount_percent'] = df['discount_percent'].fillna(
    df.groupby('product_category')['discount_percent'].transform('median')
)

# Recalculate final price.
df['final_price'] = (
    df['product_price'] * (1 - df['discount_percent']/100)
).round(2)

# Convert date columns into datetime format.
date_cols = ['transaction_date', 'delivery_date', 'return_date']

for col in date_cols:
    df[col] = pd.to_datetime(
        df[col], format='mixed', dayfirst=True, errors='coerce'
    )

# Handle invalid delivery dates.
df.loc[df['delivery_date'] < df['transaction_date'],
       'delivery_date'] = pd.NaT

# Recalculate delivery days.
df['delivery_days'] = (
    df['delivery_date'] - df['transaction_date']
).dt.days

# Standardize return flags and boolean columns.
mapping = {
    'yes': 1, 'no': 0,
    '1': 1, '0': 0,
    '1.0': 1, '0.0': 0,
    'true': 1, 'false': 0
}

for col in ['return_flag', 'has_reviews', 'loyalty_member']:
    df[col] = df[col].astype(str).str.lower().map(mapping)

# Handle inconsistent return information.
df['return_conflict'] = (
    (df['return_flag'] == 0) &
    (df['return_reason'].notna() | df['return_date'].notna())
)

df.loc[df['return_date'] < df['transaction_date'],
       'return_date'] = pd.NaT

# Handle missing and invalid ratings.
for col in ['seller_rating', 'customer_rating']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df.loc[~df[col].between(1, 5), col] = np.nan

    df[col + '_filled'] = df[col].fillna(
        df.groupby('product_category')[col].transform('median')
    )

# Handle missing payment modes.
df['payment_mode'] = df['payment_mode'].fillna('unknown')

# Standardize state names.
states = {
    'maharashtra': 'mh',
    'delhi': 'dl',
    'karnataka': 'ka',
    'tamil nadu': 'tn',
    'gujarat': 'gj',
    'andhra pradesh': 'ap',
    'uttar pradesh': 'up',
    'west bengal': 'wb',
    'haryana': 'hr',
    'punjab': 'pn',
    'rajasthan': 'rj',
    'madhya pradesh': 'mp'
}

df['buyer_state'] = df['buyer_state'].replace(states)
df['seller_state'] = df['seller_state'].replace(states)

# Handle negative and invalid shipping costs.
df['shipping_cost'] = pd.to_numeric(
    df['shipping_cost'], errors='coerce'
)

df['negative_shipping'] = df['shipping_cost'] < 0

df.loc[~df['shipping_cost'].between(0, 500),
       'shipping_cost'] = np.nan

# Identify extreme session durations.
df['session_duration_min'] = pd.to_numeric(
    df['session_duration_min'], errors='coerce'
)

df['session_outlier'] = df['session_duration_min'] > 600

df['session_outlier'].sum()

# Handle invalid quantity, GST and refund amounts.
for col in ['quantity', 'gst_amount', 'refund_amount']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df.loc[df[col] < 0, col] = np.nan

df.loc[df['quantity'] == 0, 'quantity'] = np.nan

(ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
df.to_csv(ROOT / "data/processed/ecommerce-transactions-cleaned.csv", index=False)
print("Cleaned shape:", df.shape)
