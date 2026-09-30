import os
import sys
import time
import urllib.request
import urllib.error
import safetensors
from concurrent.futures import ThreadPoolExecutor

TOKEN_PATH = os.path.expanduser(r"~\.cache\huggingface\token")
TOKEN = None
if os.path.exists(TOKEN_PATH):
    with open(TOKEN_PATH, "r") as f:
        TOKEN = f.read().strip()

SNAPSHOT_DIR = r"C:\Users\praga\.cache\huggingface\hub\models--google--paligemma2-3b-pt-224\snapshots\96eeb174da13ca1a2b247e4d0867436296c36420"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

FILES = [
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors"
]

BASE_URL = "https://huggingface.co/google/paligemma2-3b-pt-224/resolve/main/"

def get_headers(extra=None):
    h = {"User-Agent": "huggingface_hub/0.25.0"}
    if TOKEN:
        h["Authorization"] = f"Bearer {TOKEN}"
    if extra:
        h.update(extra)
    return h

def get_final_url_and_size(filename):
    url = BASE_URL + filename
    req = urllib.request.Request(url, headers=get_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        total_size = int(resp.headers.get("Content-Length", 0))
    return final_url, total_size

def download_chunk(cdn_url, start_byte, end_byte, part_path):
    max_retries = 15
    for attempt in range(max_retries):
        try:
            downloaded = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            expected_size = (end_byte - start_byte) + 1
            if downloaded == expected_size:
                return True
                
            curr_start = start_byte + downloaded
            headers = {"User-Agent": "huggingface_hub/0.25.0", "Range": f"bytes={curr_start}-{end_byte}"}
            req = urllib.request.Request(cdn_url, headers=headers)
            
            with urllib.request.urlopen(req, timeout=30) as resp, open(part_path, "ab" if downloaded > 0 else "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            
            if os.path.getsize(part_path) == expected_size:
                return True
        except Exception as e:
            time.sleep(2)
    return False

def download_file_multithreaded(filename, num_threads=8):
    dest_path = os.path.join(SNAPSHOT_DIR, filename)
    print(f"\nResolving CDN URL for {filename}...", flush=True)
    cdn_url, total_size = get_final_url_and_size(filename)
    print(f"File: {filename} | Total Size: {total_size / (1024**2):.2f} MB")
    
    # Check if existing file is valid
    if os.path.exists(dest_path) and os.path.getsize(dest_path) == total_size:
        try:
            if filename.endswith(".safetensors"):
                safetensors.safe_open(dest_path, framework="pt")
            print(f"[EXISTS & VALID] {filename} is already downloaded and verified.")
            return True
        except Exception as err:
            print(f"Existing file invalid ({err}), re-downloading...")
            os.remove(dest_path)

    # For small metadata files
    if total_size < 10 * 1024 * 1024:
        req = urllib.request.Request(cdn_url, headers={"User-Agent": "huggingface_hub/0.25.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as f:
            f.write(resp.read())
        print(f"[SUCCESS] Downloaded {filename}")
        return True

    print(f"[DOWNLOADING] {filename} ({total_size / (1024**2):.2f} MB) using {num_threads} parallel threads...", flush=True)

    chunk_size = total_size // num_threads
    part_files = []
    futures = []
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        for i in range(num_threads):
            start = i * chunk_size
            end = total_size - 1 if i == num_threads - 1 else (i + 1) * chunk_size - 1
            part_path = dest_path + f".part{i}"
            part_files.append((part_path, start, end))
            futures.append(executor.submit(download_chunk, cdn_url, start, end, part_path))

        while not all(f.done() for f in futures):
            downloaded = sum(os.path.getsize(p) for p, _, _ in part_files if os.path.exists(p))
            pct = (downloaded / total_size) * 100 if total_size > 0 else 0
            print(f"{filename}: {downloaded / (1024**2):.1f}/{total_size / (1024**2):.1f} MB ({pct:.1f}%)", flush=True)
            time.sleep(3)

    print(f"Combining {num_threads} parts into {filename}...", flush=True)
    with open(dest_path, "wb") as outfile:
        for part_path, _, _ in part_files:
            with open(part_path, "rb") as infile:
                while True:
                    c = infile.read(4 * 1024 * 1024)
                    if not c:
                        break
                    outfile.write(c)
            os.remove(part_path)

    final_bytes = os.path.getsize(dest_path)
    if final_bytes != total_size:
        print(f"ERROR: Size mismatch for {filename}! Expected {total_size}, got {final_bytes}")
        return False

    if filename.endswith(".safetensors"):
        try:
            safetensors.safe_open(dest_path, framework="pt")
            print(f"Safetensors header verification PASSED for {filename}!")
        except Exception as ve:
            print(f"Safetensors header verification FAILED for {filename}: {ve}")
            return False

    print(f"[SUCCESS] {filename} successfully downloaded and verified ({final_bytes / (1024**2):.2f} MB)")
    return True

def main():
    print("==================================================")
    print(" PALIGEMMA 2 RELIABLE MULTI-THREADED DOWNLOADER   ")
    print("==================================================")
    for f in FILES:
        success = download_file_multithreaded(f, num_threads=8)
        if not success:
            print(f"FAILED to download/verify {f}")
            sys.exit(1)
    print("\nALL WEIGHTS DOWNLOADED & VERIFIED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
