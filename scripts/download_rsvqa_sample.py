import os
import sys
import time
import urllib.request
import huggingface_hub

def main():
    target_dir = "data/rsvqa_sample"
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, "validation-00000-of-00001.parquet")
    
    print("Resolving CDN URL for RSVQA parquet sample...", flush=True)
    token = huggingface_hub.get_token()
    req = urllib.request.Request(
        "https://huggingface.co/datasets/dmarsili/RSVQA-LR-2k/resolve/main/data/validation-00000-of-00001.parquet",
        headers={"Authorization": f"Bearer {token}"}
    )
    res = urllib.request.urlopen(req)
    cdn_url = res.geturl()
    total_bytes = int(res.headers.get("Content-Length", 0))
    print(f"CDN URL resolved. Total size: {total_bytes / (1024*1024):.2f} MB ({total_bytes} bytes)", flush=True)
    
    # Resume or start fresh
    start_byte = 0
    if os.path.exists(out_path):
        start_byte = os.path.getsize(out_path)
        if start_byte == total_bytes:
            print(f"RSVQA Parquet sample already fully downloaded at {out_path} ({start_byte / (1024*1024):.2f} MB)", flush=True)
            return
        elif start_byte > total_bytes:
            os.remove(out_path)
            start_byte = 0
            
    print(f"Downloading from byte {start_byte} / {total_bytes}...", flush=True)
    start_time = time.time()
    
    with open(out_path, "ab" if start_byte > 0 else "wb") as f:
        downloaded = start_byte
        while downloaded < total_bytes:
            try:
                req_cdn = urllib.request.Request(
                    cdn_url,
                    headers={"Range": f"bytes={downloaded}-{total_bytes-1}"}
                )
                with urllib.request.urlopen(req_cdn, timeout=30) as resp:
                    chunk_size = 512 * 1024 # 512 KB
                    last_log = time.time()
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        
                        now = time.time()
                        if now - last_log >= 1.0 or downloaded == total_bytes:
                            elapsed = now - start_time
                            speed_mb = ((downloaded - start_byte) / (1024 * 1024)) / elapsed if elapsed > 0 else 0
                            pct = (downloaded / total_bytes) * 100
                            print(f"Progress: {downloaded / (1024*1024):.2f} / {total_bytes / (1024*1024):.2f} MB ({pct:.1f}%) | Speed: {speed_mb:.2f} MB/s", flush=True)
                            last_log = now
            except Exception as e:
                print(f"Connection pause ({e}), resuming from byte {downloaded}...", flush=True)
                time.sleep(2)
                
    print(f"[SUCCESS] RSVQA Parquet sample fully downloaded to {out_path} ({os.path.getsize(out_path) / (1024*1024):.2f} MB)", flush=True)

if __name__ == "__main__":
    main()
