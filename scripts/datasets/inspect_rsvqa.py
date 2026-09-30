import os
import io
import hashlib
import pandas as pd
from PIL import Image

def inspect():
    parquet_path = "data/rsvqa_sample/validation-00000-of-00001.parquet"
    df = pd.read_parquet(parquet_path)
    
    hashes = {}
    for idx, row in df.iterrows():
        b = row['image']['bytes']
        h = hashlib.sha256(b).hexdigest()[:16]
        if h not in hashes:
            hashes[h] = []
        hashes[h].append(idx)
        
    print(f"Total QA pairs: {len(df)}")
    print(f"Unique images (by SHA256): {len(hashes)}")
    print(f"Unique questions: {df['question'].nunique()}")
    print(f"Unique answers: {df['answer'].nunique()}")
    
    print("\nTop 20 most frequent questions:")
    print(df['question'].value_counts().head(20))
    
    print("\nTop 20 most frequent answers:")
    print(df['answer'].value_counts().head(20))
    
    # Check image sizes
    sizes = set()
    modes = set()
    for idx in list(range(0, len(df), 100)):
        b = df.iloc[idx]['image']['bytes']
        im = Image.open(io.BytesIO(b))
        sizes.add(im.size)
        modes.add(im.mode)
    print(f"\nImage sizes sampled: {sizes}, modes: {modes}")

if __name__ == "__main__":
    inspect()
