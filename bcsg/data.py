import os, glob
import numpy as np
import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
EVAL_SETS = {  # name: (directory, resize-to-512x512?)
    'bdd100k': (os.path.join(ROOT, 'bdd100k', 'test'), True),      # Sec. 5.2: official val split images, 512x512
    'kodak': (os.path.join(ROOT, 'kodak'), False),                 # native 768x512
    'clic': (os.path.join(ROOT, 'clic'), False),                   # native resolution
    'calib': (os.path.join(ROOT, 'bdd100k', 'calib'), True),       # BCP calibration (disjoint)
    'heldout': (os.path.join(ROOT, 'bdd100k', 'heldout'), True),   # model selection (disjoint), Sec. 5.2
}


def list_images(d):
    return sorted(glob.glob(os.path.join(d, '*.png')) + glob.glob(os.path.join(d, '*.jpg')))


def load_image(path, resize512=False):
    im = Image.open(path).convert('RGB')
    if resize512:
        im = im.resize((512, 512), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0)


def build_train_cache(src_dir, cache_path):
    """Resize every training image to 512x512 once and store as a uint8 array (memory-mapped)."""
    if os.path.exists(cache_path):
        return np.load(cache_path, mmap_mode='r')
    files = list_images(src_dir)
    arr = np.lib.format.open_memmap(cache_path + '.tmp.npy', mode='w+', dtype=np.uint8, shape=(len(files), 512, 512, 3))
    for i, f in enumerate(files):
        arr[i] = np.asarray(Image.open(f).convert('RGB').resize((512, 512), Image.BICUBIC))
    arr.flush(); del arr
    os.replace(cache_path + '.tmp.npy', cache_path)
    return np.load(cache_path, mmap_mode='r')


class CropSampler:  # noqa: E302
    """Random crop + horizontal flip sampler over the cached training array (seeded)."""
    def __init__(self, arr, crop, seed):
        self.arr, self.crop = arr, crop
        self.rng = np.random.RandomState(seed)
        self.n_images = len(arr)

    def __len__(self):
        return self.n_images

    def batch(self, n):
        out = np.empty((n, self.crop, self.crop, 3), np.uint8)
        for j in range(n):
            i = self.rng.randint(len(self.arr))
            y, x = self.rng.randint(0, 512 - self.crop + 1, size=2)
            p = self.arr[i, y:y + self.crop, x:x + self.crop]
            out[j] = p[:, ::-1] if self.rng.rand() < 0.5 else p
        return torch.from_numpy(out).permute(0, 3, 1, 2).float().div(255.0)


class _CropStream(torch.utils.data.IterableDataset):
    def __init__(self, files, crop, seed):
        super().__init__()
        self.files, self.crop, self.seed = list(files), crop, seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.RandomState(self.seed * 1009 + (wi.id if wi else 0))
        while True:
            f = self.files[rng.randint(len(self.files))]
            a = np.asarray(Image.open(f).convert('RGB').resize((512, 512), Image.BICUBIC))
            y, x = rng.randint(0, 512 - self.crop + 1, size=2)
            p = a[y:y + self.crop, x:x + self.crop]
            if rng.rand() < 0.5:
                p = p[:, ::-1]
            yield torch.from_numpy(np.ascontiguousarray(p)).permute(2, 0, 1)


class StreamSampler:
    """Same sampling as CropSampler (resize to 512x512, random crop, random horizontal flip) but decoded on
    the fly by `workers` DataLoader processes, for training sets too large to cache (full BDD100K: the
    512x512 uint8 cache of 64,900 images would need ~51 GB).  Seeded per worker; not bit-identical to
    CropSampler."""
    def __init__(self, files, crop, seed, batch, workers=4):
        self.n_images = len(files)
        self.batch_size = batch
        dl = torch.utils.data.DataLoader(_CropStream(files, crop, seed), batch_size=batch, num_workers=workers,
                                         persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)
        self._it = iter(dl)

    def __len__(self):
        return self.n_images

    def batch(self, n):
        assert n == self.batch_size
        return next(self._it).float().div(255.0)
