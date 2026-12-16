"""Object-detection utilities for the perception experiments (Sec. 5.5, Tables 17/19).

Classes: the 10 BDD100K detection classes, in this order (YOLO class ids 0..9):
  pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign
Labels: official BDD100K detection JSON (bdd100k_labels_images_{train,val}.json or det_20 det_{train,val}.json),
or the FiftyOne export of the val split (HF dataset dgural/bdd100k, samples.json; relative [x, y, w, h] boxes).
Evaluation: COCO-style AP (101-point interpolated precision, greedy matching by score, IoU 0.50:0.05:0.95),
reported as mAP@0.5, mAP@0.5:0.95 and AP_S (ground-truth area < 32^2 pixels, measured in ORIGINAL 1280x720
coordinates as in COCO; detections are made on the 512x512 decoded image and rescaled).  Classes without
ground truth in an area range are excluded from that average.
"""
import json
import os
import numpy as np

CLASSES = ['pedestrian', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle', 'traffic light', 'traffic sign']
ALIASES = {'person': 'pedestrian', 'bike': 'bicycle', 'motor': 'motorcycle'}
CID = {c: i for i, c in enumerate(CLASSES)}
# smoke tests only: a COCO-pretrained detector mapped onto the BDD classes (rider has no COCO counterpart)
COCO_TO_BDD = {0: 0, 1: 7, 2: 2, 3: 6, 5: 4, 6: 5, 7: 3, 9: 8, 11: 9}
IOUS = np.round(np.arange(0.5, 0.951, 0.05), 2)
SMALL = 32.0 ** 2


def _cls(name):
    name = ALIASES.get(name, name)
    return CID.get(name)


def load_labels(path):
    """-> {image file name: (W, H, array[n, 5] = x1, y1, x2, y2, class) in original pixel coordinates}."""
    d = json.load(open(path))
    out = {}
    if isinstance(d, dict) and 'samples' in d:                         # FiftyOne export
        for s in d['samples']:
            W, H = s['metadata']['width'], s['metadata']['height']
            boxes = []
            for det in ((s.get('detections') or {}).get('detections') or []):
                c = _cls(det['label'])
                if c is None: continue
                x, y, w, h = det['bounding_box']
                boxes.append([x * W, y * H, (x + w) * W, (y + h) * H, c])
            out[os.path.basename(s['filepath'])] = (W, H, np.array(boxes, float).reshape(-1, 5))
        return out
    frames = d['frames'] if isinstance(d, dict) and 'frames' in d else d    # official list format
    for fr in frames:
        boxes = []
        for lab in fr.get('labels') or []:
            c = _cls(lab.get('category', ''))
            b = lab.get('box2d')
            if c is None or b is None: continue
            boxes.append([b['x1'], b['y1'], b['x2'], b['y2'], c])
        out[fr['name']] = (1280, 720, np.array(boxes, float).reshape(-1, 5))
    return out


def to_yolo_txt(W, H, boxes):
    lines = []
    for x1, y1, x2, y2, c in boxes:
        cx, cy, w, h = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H
        if w > 0 and h > 0:
            lines.append(f'{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
    return '\n'.join(lines) + ('\n' if lines else '')


def _iou(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def _ap(tp, scores, n_gt):
    if n_gt == 0: return None
    if len(scores) == 0: return 0.0
    o = np.argsort(-scores, kind='mergesort'); tp = tp[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
    for i in range(len(prec) - 2, -1, -1): prec[i] = max(prec[i], prec[i + 1])
    rs = np.linspace(0, 1, 101); idx = np.searchsorted(rec, rs, side='left')
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def evaluate_map(preds, gts, area_range=(0, np.inf)):
    """preds/gts: dict image -> arrays in ORIGINAL coordinates; preds [n, 6] = x1 y1 x2 y2 score class,
    gts [m, 5].  Returns {'map50', 'map5095', 'ap_per_class50'} (COCO-style area-range handling)."""
    res = np.full((len(IOUS), len(CLASSES)), np.nan)
    for c in range(len(CLASSES)):
        for ti, thr in enumerate(IOUS):
            tps, scs, ngt = [], [], 0
            for im, g in gts.items():
                g = g[g[:, 4] == c]; p = preds.get(im, np.zeros((0, 6))); p = p[p[:, 5] == c]
                ga = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
                gign = (ga < area_range[0]) | (ga >= area_range[1])
                ngt += int((~gign).sum())
                p = p[np.argsort(-p[:, 4], kind='mergesort')]
                matched = np.zeros(len(g), bool)
                ious = _iou(p[:, :4], g[:, :4]) if len(p) and len(g) else np.zeros((len(p), len(g)))
                for j in range(len(p)):
                    best, bi = thr - 1e-10, -1
                    for gi in np.argsort(gign, kind='mergesort'):        # non-ignored ground truth first
                        if matched[gi]: continue
                        if bi >= 0 and not gign[bi] and gign[gi]: break
                        if ious[j, gi] < best: continue
                        best, bi = ious[j, gi], gi
                    if bi >= 0:
                        matched[bi] = True
                        if gign[bi]: continue                             # matched an ignored gt -> ignored
                        tps.append(1); scs.append(p[j, 4])
                    else:
                        pa = (p[j, 2] - p[j, 0]) * (p[j, 3] - p[j, 1])
                        if pa < area_range[0] or pa >= area_range[1]: continue
                        tps.append(0); scs.append(p[j, 4])
            ap = _ap(np.array(tps, float), np.array(scs, float), ngt)
            res[ti, c] = np.nan if ap is None else ap
    with np.errstate(all='ignore'):
        return {'map50': float(np.nanmean(res[0])) if np.isfinite(res[0]).any() else float('nan'),
                'map5095': float(np.nanmean(res)) if np.isfinite(res).any() else float('nan'),
                'ap_per_class50': res[0].tolist()}


def coco_metrics(preds, gts):
    a = evaluate_map(preds, gts); s = evaluate_map(preds, gts, (0, SMALL))
    return {'map50': 100 * a['map50'], 'map5095': 100 * a['map5095'], 'ap_s': 100 * s['map5095']}


class Detector:
    """Frozen YOLOv8 detector (Ultralytics) used for evaluation.  predict(img_uint8_rgb_hwc) -> [n, 6] in the
    coordinates of the input image (x1 y1 x2 y2 score class-id in CLASSES)."""
    def __init__(self, weights, imgsz=640, device='cpu', conf=0.001, iou=0.7, max_det=300):
        from ultralytics import YOLO
        self.m = YOLO(weights)
        names = [self.m.names[i].lower() for i in sorted(self.m.names)]
        if [ALIASES.get(n, n) for n in names] == CLASSES:
            self.map = {i: i for i in range(10)}; self.kind = 'bdd'
        elif len(names) == 80 and names[0] == 'person':
            self.map = COCO_TO_BDD; self.kind = 'coco (smoke test only)'
        else:
            raise ValueError(f'detector classes not recognised: {names[:12]}')
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, device=device, verbose=False)

    def predict(self, img):
        r = self.m.predict(np.ascontiguousarray(img[..., ::-1]), **self.kw)[0]      # ultralytics expects BGR
        b = r.boxes
        xyxy, sc, cl = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
        keep = np.array([c in self.map for c in cl], bool)
        out = np.zeros((int(keep.sum()), 6))
        if keep.any():
            out[:, :4], out[:, 4] = xyxy[keep], sc[keep]
            out[:, 5] = [self.map[c] for c in cl[keep]]
        return out


def tensor_to_uint8(x):
    """[1, 3, H, W] float in [0, 1] -> HxWx3 uint8 RGB."""
    return (x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def rescale(pred, from_wh, to_wh):
    p = pred.copy()
    p[:, [0, 2]] *= to_wh[0] / from_wh[0]; p[:, [1, 3]] *= to_wh[1] / from_wh[1]
    return p
