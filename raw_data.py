import pandas as pd
import numpy as np

df = pd.read_csv('dataset.csv')

print("\n=== Dataset Info ===")
df.info(memory_usage="deep")

print("\n=== Shape ===")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n=== Missing Values Per Column ===")
missing = df.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))

print("\n=== Column Types Summary ===")
print(df.dtypes.value_counts())

print("\n=== All Unique Values in Key Categorical Columns ===")
key_cats = ['Protocol', 'L7Protocol', 'ProtocolName', 'Label']
for col in key_cats:
    if col in df.columns:
        unique_vals = df[col].unique()
        print(f"{col} ({len(unique_vals)} unique):")
        print(unique_vals)
        print(f"{col} ({df[col].nunique()} unique):")
        print(df[col].value_counts(dropna=False))
        print()

print("\n=== Numerical Feature Statistics ===")
num_stats = df.describe(percentiles=[.01, .25, .5, .75, .99]).transpose()
print(num_stats)

print("\n=== Skewness and Kurtosis ===")
skewness = df.skew(numeric_only=True)
kurtosis = df.kurt(numeric_only=True)
stats = pd.DataFrame({'Skew': skewness, 'Kurtosis': kurtosis})
print(stats.sort_values(by='Skew', ascending=False).head(10))

print("\n=== Top Correlated Features ===")
corr_matrix = df.corr(numeric_only=True)
high_corr = corr_matrix.unstack().dropna().sort_values(key=abs, ascending=False)
top_corr = high_corr[high_corr < 1].drop_duplicates().head(10)
print(top_corr)

if 'Flow.Duration' in df.columns:
    print("\n=== Flow Duration Summary (in microseconds) ===")
    flow_dur = df['Flow.Duration']
    print(f"Mean: {flow_dur.mean():.2f}")
    print(f"Min: {flow_dur.min():.2f}")
    print(f"Max: {flow_dur.max():.2f}")
    print(f"Std: {flow_dur.std():.2f}")

print("\n=== Columns with Single Unique Value (constant) ===")
const_cols = [col for col in df.columns if df[col].nunique(dropna=False) == 1]
print(const_cols)

print("\n=== Columns with ≥95% Mode Frequency ===")
high_mode_cols = []

for col in df.select_dtypes(include=[np.number, "object"]):
    mode_val = df[col].mode(dropna=True)
    if not mode_val.empty:
        freq = (df[col] == mode_val[0]).sum() / df.shape[0]
        if freq >= 0.95:
            high_mode_cols.append((col, mode_val[0], freq))

high_mode_cols = sorted(high_mode_cols, key=lambda x: -x[2])
for col, val, freq in high_mode_cols:
    print(f"{col}: Mode = {val!r}, Frequency = {freq:.2%}")

print("\n=== Memory Usage Tip ===")
mem_usage_MB = df.memory_usage(deep=True).sum() / 1024**2
print(f"Current memory usage of dataframe: {mem_usage_MB:.2f} MB")