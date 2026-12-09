"""Conventional codecs (Sec. 5.3): JPEG (libjpeg-turbo via Pillow, 4:2:0), WebP (libwebp via Pillow),
JPEG2000 (OpenJPEG via Pillow, irreversible, rate-targeted quality layer), AVIF (libavif via Pillow >= 11.3,
speed 6, 4:2:0) and VVC Intra (VTM reference software EncoderApp/DecoderApp, all-intra configuration,
4:4:4, 8-bit).  Every size is the length of the encoded file; every metric is measured on the decoded file.

VTM: set BCSG_VTM_DIR to the directory with EncoderApp, DecoderApp and cfg/encoder_intra_vtm.cfg
(scripts/build_vtm.sh builds VTM-23.5 there; default <repo>/third_party/vtm).  The RGB image is converted
to YCbCr (BT.709, full range, 8 bit), coded as 4:4:4 with --InputChromaFormat=444, decoded and converted back
(the same procedure as CompressAI's VTM benchmark).
"""
import io, os, subprocess, tempfile, time, shutil
import numpy as np
from PIL import Image

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODECS = ('jpeg', 'webp', 'jpeg2000', 'avif', 'vvc')
GRID = {
    'jpeg': [5, 10, 20, 30, 40, 50, 60, 70, 75, 80, 85, 90, 95],
    'webp': [0, 5, 10, 20, 30, 40, 50, 60, 70, 75, 80, 90, 95, 100],
    'jpeg2000': [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0],   # target bpp
    'avif': [0, 5, 10, 20, 30, 40, 50, 55, 62, 70, 80, 90, 100],
    'vvc': [22, 27, 32, 37, 42, 47],      # QP 22..47 (CTC points; --vvc_qps 22:47:1 for the full range)
}
AVIF_SPEED = 6


def vtm_dir():
    return os.environ.get('BCSG_VTM_DIR', os.path.join(P, 'third_party', 'vtm'))


def vtm_available():
    d = vtm_dir()
    return all(os.path.exists(os.path.join(d, f)) for f in ('EncoderApp', 'DecoderApp', 'encoder_intra_vtm.cfg'))


def avif_available():
    from PIL import features
    return bool(features.check('avif'))


# BT.709 full-range RGB <-> YCbCr
_KR, _KB = 0.2126, 0.0722
def rgb2ycbcr(a):
    a = a.astype(np.float64)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = _KR * r + (1 - _KR - _KB) * g + _KB * b
    cb = (b - y) / (2 * (1 - _KB)) + 128.0
    cr = (r - y) / (2 * (1 - _KR)) + 128.0
    return np.clip(np.round(np.stack([y, cb, cr])), 0, 255).astype(np.uint8)       # planar [3,H,W]


def ycbcr2rgb(p):
    y, cb, cr = [c.astype(np.float64) for c in p]
    r = y + 2 * (1 - _KR) * (cr - 128.0)
    b = y + 2 * (1 - _KB) * (cb - 128.0)
    g = (y - _KR * r - _KB * b) / (1 - _KR - _KB)
    return np.clip(np.round(np.stack([r, g, b], -1)), 0, 255).astype(np.uint8)


def _vtm(im, qp):
    d = vtm_dir()
    a = np.asarray(im.convert('RGB'))
    H, W = a.shape[:2]
    with tempfile.TemporaryDirectory(prefix='vtm_') as td:
        yuv, bit, rec = os.path.join(td, 'in.yuv'), os.path.join(td, 'out.bin'), os.path.join(td, 'rec.yuv')
        rgb2ycbcr(a).tofile(yuv)
        t = time.perf_counter()
        subprocess.run([os.path.join(d, 'EncoderApp'), '-c', os.path.join(d, 'encoder_intra_vtm.cfg'), '-i', yuv, '-b', bit,
                        '-o', os.devnull, '-q', str(int(qp)), '-wdt', str(W), '-hgt', str(H), '-f', '1', '-fr', '1',
                        '--InputBitDepth=8', '--OutputBitDepth=8', '--OutputBitDepthC=8', '--InputChromaFormat=444',
                        '--ChromaFormatIDC=444', '--InternalBitDepth=8', '--ConformanceWindowMode=1'],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        te = time.perf_counter() - t
        t = time.perf_counter()
        subprocess.run([os.path.join(d, 'DecoderApp'), '-b', bit, '-o', rec, '-d', '8'], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        r = np.fromfile(rec, np.uint8).reshape(3, H, W)
        td_ = time.perf_counter() - t
        data = open(bit, 'rb').read()
    return data, Image.fromarray(ycbcr2rgb(r)), te, td_


def encode_decode(im, codec, q, reps=3):
    """-> (bits, decoded PIL image, t_enc_ms, t_dec_ms); times = median over `reps` repetitions
    (VVC: one repetition, the reference encoder takes seconds per image)."""
    im = im.convert('RGB')
    if codec == 'vvc':
        data, rec, te, td = _vtm(im, q)
        return 8 * len(data), rec, 1000 * te, 1000 * td
    npix = im.size[0] * im.size[1]
    ts = []
    for _ in range(reps):
        buf = io.BytesIO(); t = time.perf_counter()
        if codec == 'jpeg':
            im.save(buf, 'JPEG', quality=int(q), subsampling='4:2:0')
        elif codec == 'webp':
            im.save(buf, 'WEBP', quality=int(q), method=4)
        elif codec == 'jpeg2000':
            # rate-targeted single quality layer: compression ratio = 24 bpp / target bpp
            im.save(buf, 'JPEG2000', quality_mode='rates', quality_layers=[24.0 / float(q)], irreversible=True)
        elif codec == 'avif':
            im.save(buf, 'AVIF', quality=int(q), speed=AVIF_SPEED, subsampling='4:2:0')
        else:
            raise ValueError(codec)
        ts.append(time.perf_counter() - t)
    data = buf.getvalue(); td = []
    for _ in range(reps):
        t = time.perf_counter(); rec = Image.open(io.BytesIO(data)).convert('RGB'); rec.load(); td.append(time.perf_counter() - t)
    return 8 * len(data), rec, 1000 * float(np.median(ts)), 1000 * float(np.median(td))


def jpeg2000_rc(im, target_bits):
    """Native JPEG2000 rate control: one quality layer at the target size (Sec. 5.3)."""
    npix = im.size[0] * im.size[1]
    return encode_decode(im, 'jpeg2000', max(target_bits / npix, 1e-3))


def rc_select(im, codec, budget_bits, grid=None):
    """Highest quality whose file fits the budget (JPEG / WebP / AVIF / VVC).  Returns (q, result) or the
    lowest-quality result if nothing fits (then the file violates the budget)."""
    grid = list(grid or GRID[codec])
    order = sorted(grid, reverse=(codec != 'vvc'))          # high quality first (VVC: low QP = high quality)
    last = None
    for q in order:
        res = encode_decode(im, codec, q)
        last = (q, res)
        if res[0] <= budget_bits:
            return q, res
    return last
