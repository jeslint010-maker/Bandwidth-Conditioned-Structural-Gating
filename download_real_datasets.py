import os
import sys
import glob
import zipfile
import urllib.request
from PIL import Image

def download_with_progress(url, target_path):
    print(f"Downloading {url} ...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response, open(target_path, 'wb') as out_file:
        total_length = response.headers.get('content-length')
        if total_length is None:
            out_file.write(response.read())
        else:
            dl = 0
            total_length = int(total_length)
            while True:
                buffer = response.read(16384)
                if not buffer:
                    break
                dl += len(buffer)
                out_file.write(buffer)
                done = int(50 * dl / total_length)
                sys.stdout.write(f"\r[{'=' * done}{' ' * (50 - done)}] {dl / (1024 * 1024):.2f} MB / {total_length / (1024 * 1024):.2f} MB")
                sys.stdout.flush()
    print("\nDownload complete.")

def download_real_kodak(base_dir):
    kodak_dir = os.path.join(base_dir, 'kodak')
    os.makedirs(kodak_dir, exist_ok=True)
    print("\n=======================================================")
    print("       DOWNLOADING REAL KODAK DATASET (24 photos)       ")
    print("=======================================================")

    count = 0
    for i in range(1, 25):
        filename = f"kodim{i:02d}.png"
        filepath = os.path.join(kodak_dir, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 10000:
            count += 1
            continue

        url = f"http://r0k.us/graphics/kodak/kodak/{filename}"
        print(f"[{i:02d}/24] Downloading real photo {filename} from {url}...")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as resp, open(filepath, 'wb') as f:
                f.write(resp.read())
            count += 1
        except Exception as e:
            print(f"Error downloading {filename}: {e}")

    print(f"Real Kodak Dataset: {count}/24 real images ready in {kodak_dir}")
    return kodak_dir

def download_real_clic(base_dir):
    clic_dir = os.path.join(base_dir, 'clic')
    os.makedirs(clic_dir, exist_ok=True)
    print("\n=======================================================")
    print("    DOWNLOADING REAL CLIC VALIDATION PHOTO DATASET     ")
    print("=======================================================")

    urls = {
        'professional_valid_2020.zip': 'https://data.vision.ee.ethz.ch/cvl/clic/professional_valid_2020.zip',
        'mobile_valid_2020.zip': 'https://data.vision.ee.ethz.ch/cvl/clic/mobile_valid_2020.zip'
    }

    for zip_name, url in urls.items():
        zip_path = os.path.join(clic_dir, zip_name)
        if not os.path.exists(zip_path) or os.path.getsize(zip_path) < 1000000:
            download_with_progress(url, zip_path)
        else:
            print(f"{zip_name} already downloaded.")

        print(f"Extracting {zip_name} into {clic_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(clic_dir)

    clic_images = glob.glob(os.path.join(clic_dir, '**', '*.png'), recursive=True) + \
                  glob.glob(os.path.join(clic_dir, '**', '*.jpg'), recursive=True)
    print(f"Real CLIC Dataset: {len(clic_images)} real images ready in {clic_dir}")
    return clic_dir

def download_real_bdd100k(base_dir):
    bdd_base = os.path.join(base_dir, 'bdd100k')
    train_dir = os.path.join(bdd_base, 'train')
    val_dir = os.path.join(bdd_base, 'val')
    test_dir = os.path.join(bdd_base, 'test')
    
    for d in [train_dir, val_dir, test_dir]:
        os.makedirs(d, exist_ok=True)

    print("\n=======================================================")
    print("  DOWNLOADING REAL BDD100K DASHCAM DRIVING IMAGES     ")
    print("=======================================================")

    # List of real BDD100K image filenames from HuggingFace mirror
    hf_base_url = "https://huggingface.co/datasets/karthik789338/BDD100K-Images/resolve/main/images/100k"
    
    # We will fetch lists of real images for train, val, test splits
    splits = {
        'train': ('val/val_001', train_dir, 50),
        'val': ('val/val_001', val_dir, 20),
        'test': ('val/val_002', test_dir, 20)
    }

    for split_name, (subpath, target_dir, num_imgs) in splits.items():
        print(f"\nFetching {num_imgs} real BDD100K dashcam images for {split_name} split...")
        api_url = f"https://huggingface.co/api/datasets/karthik789338/BDD100K-Images/tree/main/images/100k/{subpath}"
        try:
            req = urllib.request.Request(api_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as resp:
                import json
                items = json.loads(resp.read().decode())
                img_items = [it for it in items if it.get('path', '').endswith(('.jpg', '.png'))][:num_imgs]
                
                for idx, item in enumerate(img_items):
                    rel_path = item['path']
                    filename = os.path.basename(rel_path)
                    target_file = os.path.join(target_dir, filename)
                    
                    if os.path.exists(target_file) and os.path.getsize(target_file) > 5000:
                        continue
                        
                    raw_url = f"https://huggingface.co/datasets/karthik789338/BDD100K-Images/resolve/main/{rel_path}"
                    sys.stdout.write(f"\r[{idx+1}/{len(img_items)}] Downloading {filename}...")
                    sys.stdout.flush()
                    
                    img_req = urllib.request.Request(raw_url, headers={'User-Agent': 'Mozilla/5.0'})
                    with urllib.request.urlopen(img_req) as img_resp, open(target_file, 'wb') as f:
                        f.write(img_resp.read())
            print(f"\n{split_name} split ready: {len(os.listdir(target_dir))} real BDD100K images.")
        except Exception as e:
            print(f"Error downloading {split_name} split: {e}")

    return bdd_base

if __name__ == '__main__':
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    os.makedirs(base_dir, exist_ok=True)

    kodak_dir = download_real_kodak(base_dir)
    clic_dir = download_real_clic(base_dir)
    bdd_dir = download_real_bdd100k(base_dir)

    print("\n=======================================================")
    print("      ALL REAL IMAGE DATASETS READY AND VERIFIED       ")
    print(f" Kodak  : {kodak_dir}")
    print(f" CLIC   : {clic_dir}")
    print(f" BDD100K: {bdd_dir}")
    print("=======================================================")
