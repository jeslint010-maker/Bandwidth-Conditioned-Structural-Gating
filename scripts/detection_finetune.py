"""Fine-tune the frozen task detector of Sec. 5.5: YOLOv8n (COCO-pretrained, Ultralytics) on the 10 BDD100K
detection classes, 50 epochs at 640 px, then frozen for L_task (bcsg/task.py, train.py --beta) and for the
detection metrics (scripts/detection_eval.py).

Data (no leakage into the reported metrics):
  train = data/bdd100k/train images with the official TRAIN labels;
  val   = data/bdd100k/heldout images (also training-split images, official TRAIN labels);
  the official val split (data/bdd100k/test), on which mAP is reported, is never used here.
Needs data/labels/bdd100k_labels_images_train.json (or det_train.json), see scripts/download_data.py.

  python scripts/detection_finetune.py                       # manuscript protocol -> weights/yolov8n_bdd100k.pt
  python scripts/detection_finetune.py --smoke               # pipeline check only: 8+4 labelled VAL images,
                                                             # 1 epoch at 128 px -> weights/smoke/ (never use for results)
"""
import os, sys, argparse, shutil, glob
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P)
from bcsg import detection as D
from bcsg.data import ROOT

W = os.environ.get('BCSG_WEIGHTS', os.path.join(P, 'weights'))


def build(out, splits, labels):
    for sp, (img_dir, names) in splits.items():
        os.makedirs(os.path.join(out, 'images', sp), exist_ok=True); os.makedirs(os.path.join(out, 'labels', sp), exist_ok=True)
        n = 0
        for nm in names:
            if nm not in labels: continue
            src = os.path.join(img_dir, nm); dst = os.path.join(out, 'images', sp, nm)
            if not os.path.exists(dst): os.symlink(os.path.abspath(src), dst)
            Wd, Hd, b = labels[nm]
            open(os.path.join(out, 'labels', sp, os.path.splitext(nm)[0] + '.txt'), 'w').write(D.to_yolo_txt(Wd, Hd, b))
            n += 1
        print(sp, n, 'labelled images')
    yml = os.path.join(out, 'data.yaml')
    open(yml, 'w').write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnames:\n" +
                         ''.join(f"  {i}: {c}\n" for i, c in enumerate(D.CLASSES)))
    return yml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', default='', help='official train label JSON (default: data/labels/*train*.json)')
    ap.add_argument('--weights', default=os.path.join(W, 'yolov8n.pt')); ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--imgsz', type=int, default=640); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default=''); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--val_labels', default=os.path.join(ROOT, 'labels', 'bdd100k_val.json'))
    a = ap.parse_args()
    from ultralytics import YOLO
    if a.smoke:
        labels = D.load_labels(a.val_labels)
        te = os.path.join(ROOT, 'bdd100k', 'test'); names = [n for n in sorted(os.listdir(te)) if n in labels]
        out = os.path.join(W, 'smoke', 'bdd_yolo'); shutil.rmtree(out, ignore_errors=True)
        yml = build(out, {'train': (te, names[:8]), 'val': (te, names[8:12])}, labels)
        a.epochs, a.imgsz, a.batch = 1, 128, 4; dest = os.path.join(W, 'smoke', 'yolov8n_bdd100k_smoke.pt')
    else:
        lp = a.labels or next(iter(sorted(glob.glob(os.path.join(ROOT, 'labels', '*train*.json')))), None)
        if not lp: sys.exit('official BDD100K train labels missing: see scripts/download_data.py (manual download)')
        labels = D.load_labels(lp)
        tr, he = os.path.join(ROOT, 'bdd100k', 'train'), os.path.join(ROOT, 'bdd100k', 'heldout')
        out = os.path.join(ROOT, 'bdd100k_yolo')
        yml = build(out, {'train': (tr, sorted(os.listdir(tr))), 'val': (he, sorted(os.listdir(he)))}, labels)
        dest = os.path.join(W, 'yolov8n_bdd100k.pt')
    m = YOLO(a.weights)
    r = m.train(data=yml, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed, deterministic=True, device=a.device or None,
                workers=0 if a.smoke else a.workers, project=os.path.join(W, 'runs'), name='smoke' if a.smoke else 'yolov8n_bdd100k',
                exist_ok=True, plots=False, verbose=False, amp=not a.smoke)
    best = os.path.join(str(r.save_dir) if r is not None and hasattr(r, 'save_dir') else str(m.trainer.save_dir), 'weights', 'best.pt')
    os.makedirs(os.path.dirname(dest), exist_ok=True); shutil.copy(best, dest)
    print('detector ->', dest)


if __name__ == '__main__':
    main()
