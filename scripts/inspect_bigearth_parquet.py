import pandas as pd
import glob
import os

cache_dir = os.path.expanduser('~/.cache/huggingface/hub/datasets--timm--bigearthnet-v2-rgb-nir-swir')
parquets = glob.glob(cache_dir + '/**/*.parquet', recursive=True)
if not parquets:
    print("No parquet found")
    exit(1)

path = parquets[0]
df = pd.read_parquet(path)

print("Columns:", df.columns.tolist())
print("Total rows:", len(df))
print("\nSample Row 0:")
row = df.iloc[0]
for col in df.columns:
    val = row[col]
    if isinstance(val, dict) and 'bytes' in val:
        print(f"  {col}: Image bytes dict ({len(val['bytes'])} bytes)")
    elif isinstance(val, (bytes, bytearray)):
        print(f"  {col}: Raw bytes ({len(val)} bytes)")
    else:
        print(f"  {col}: {val}")
