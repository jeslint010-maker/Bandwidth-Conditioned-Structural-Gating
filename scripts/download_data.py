"""Download data for the experiments.

  python scripts/download_data.py                 reduced protocol used for the released CPU results (default)
  python scripts/download_data.py --full          manuscript protocol (Sec. 5.2)
  python scripts/download_data.py --traces        Raca et al. 5G traces (Sec. 5.6)
  python scripts/download_data.py --labels        BDD100K val detection labels (Sec. 5.5)

Images: Kodak (24 PNG, r0k.us), CLIC 2020 professional validation (41 PNG, ETH server) and BDD100K from the
public Hugging Face mirror karthik789338/BDD100K-Images (official 100k images, folders train_001..train_014,
val_001..val_002).  Splits (disjoint, deterministic: sorted file names):
                      reduced (default)                          --full (Sec. 5.2)
  bdd100k/train    first --n_train (3000) of train_001..003     all train images except heldout and calib (~64,900)
  bdd100k/heldout  first 200 of train_005                       first 5000 of train_005 (model selection)
  bdd100k/calib    first 100 of train_004                       first 100 of train_004 (BCP calibration)
  bdd100k/test     first --n_test (200) of the official val     the whole official val split (10,000)
Labels (--labels): val detection boxes from the FiftyOne export of BDD100K on Hugging Face (dgural/bdd100k,
  samples.json) -> data/labels/bdd100k_val.json.  TRAIN labels (needed only to fine-tune the detector,
  scripts/detection_finetune.py) are not redistributed publicly: download bdd100k_labels_release.zip (or
  bdd100k_det_20_labels_trainval.zip) after registering at https://bdd-data.berkeley.edu and place
  bdd100k_labels_images_train.json (or det_train.json) in data/labels/.
Traces (--traces): https://github.com/uccmisl/5Gdataset -> data/traces5g/5G-production-dataset/...
"""
import os, sys, json, zipfile, urllib.request, argparse, re
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
HF = "https://huggingface.co/datasets/karthik789338/BDD100K-Images"
LABELS_URL = "https://huggingface.co/datasets/dgural/bdd100k/resolve/main/samples.json"
TRACES_URL = "https://github.com/uccmisl/5Gdataset/archive/refs/heads/master.zip"
UA = {'User-Agent': 'Mozilla/5.0'}


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return True
    err = None
    for _ in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                data = r.read()
            open(path + '.part', 'wb').write(data); os.replace(path + '.part', path); return True
        except Exception as e:
            err = e
    print('FAILED', url, err); return False


def hf_list(sub):
    """All .jpg paths of one mirror folder (the tree API pages at 1000 entries; follow the Link header)."""
    url = f"https://huggingface.co/api/datasets/karthik789338/BDD100K-Images/tree/main/images/100k/{sub}"
    out = []
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            out += [x['path'] for x in json.loads(r.read()) if x['path'].endswith('.jpg')]
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get('Link', '') or '')
            url = m.group(1) if m else None
    return sorted(out)


def splits(full, n_train, n_test):
    calib = hf_list('train/train_004')[:100]
    if not full:
        tr = sum([hf_list(f'train/train_{i:03d}') for i in (1, 2, 3)], [])
        return {'train': tr[:n_train], 'calib': calib, 'heldout': hf_list('train/train_005')[:200],
                'test': hf_list('val/val_001')[:n_test or 200]}
    held = hf_list('train/train_005')[:5000]
    excl = set(held) | set(calib)
    tr = [p for i in range(1, 15) for p in hf_list(f'train/train_{i:03d}') if p not in excl]
    te = hf_list('val/val_001') + hf_list('val/val_002')
    return {'train': tr, 'calib': calib, 'heldout': held, 'test': te[:n_test] if n_test else te}


def images(a):
    jobs = []
    kd = os.path.join(ROOT, 'kodak'); os.makedirs(kd, exist_ok=True)
    jobs += [(f"https://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png", os.path.join(kd, f"kodim{i:02d}.png")) for i in range(1, 25)]
    sp = splits(a.full, a.n_train, a.n_test)
    bdd = os.path.join(ROOT, 'bdd100k')
    for k, lst in sp.items():
        d = os.path.join(bdd, k); os.makedirs(d, exist_ok=True)
        jobs += [(f"{HF}/resolve/main/{p}", os.path.join(d, os.path.basename(p))) for p in lst]
    json.dump({k: [os.path.basename(p) for p in v] for k, v in sp.items()}, open(os.path.join(bdd, 'splits.json'), 'w'))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))
    cd = os.path.join(ROOT, 'clic'); os.makedirs(cd, exist_ok=True)
    zp = os.path.join(ROOT, 'professional_valid_2020.zip')
    if fetch('https://data.vision.ee.ethz.ch/cvl/clic/professional_valid_2020.zip', zp):
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if n.lower().endswith('.png'):
                    open(os.path.join(cd, os.path.basename(n)), 'wb').write(z.read(n))
    for d in ['kodak', 'clic', 'bdd100k/train', 'bdd100k/calib', 'bdd100k/heldout', 'bdd100k/test']:
        print(d, len(os.listdir(os.path.join(ROOT, d))))


def labels():
    d = os.path.join(ROOT, 'labels'); os.makedirs(d, exist_ok=True)
    ok = fetch(LABELS_URL, os.path.join(d, 'bdd100k_val.json'))
    print('val labels:', 'ok' if ok else 'FAILED', '| train labels: manual download required (see module docstring)')


def traces():
    d = os.path.join(ROOT, 'traces5g'); os.makedirs(d, exist_ok=True)
    zp = os.path.join(d, '5Gdataset.zip')
    if fetch(TRACES_URL, zp):
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if '/5G-production-dataset/' in n and n.endswith('.csv'):
                    rel = n.split('/', 1)[1]; out = os.path.join(d, rel)
                    os.makedirs(os.path.dirname(out), exist_ok=True); open(out, 'wb').write(z.read(n))
    print('driving download traces:', len([f for f in os.listdir(os.path.join(d, '5G-production-dataset', 'Download', 'Driving'))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true'); ap.add_argument('--n_train', type=int, default=3000)
    ap.add_argument('--n_test', type=int, default=0, help='0 = 200 (reduced) or all 10,000 val images (--full)')
    ap.add_argument('--traces', action='store_true'); ap.add_argument('--labels', action='store_true')
    ap.add_argument('--only', choices=['images', 'labels', 'traces'], default=None)
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    if a.only in (None, 'images') and not (a.traces or a.labels) or a.only == 'images':
        images(a)
    if a.labels or a.only == 'labels': labels()
    if a.traces or a.only == 'traces': traces()


if __name__ == '__main__':
    main()
