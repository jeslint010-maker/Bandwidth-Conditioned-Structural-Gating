"""Frozen downstream detector for the perception-aware loss L_task (Sec. 3.4, Eqs. 7-8) and for detection
evaluation (scripts/detection_eval.py).

Detector (Sec. 5.5): YOLOv8n (Ultralytics, COCO-pretrained) fine-tuned on uncompressed BDD100K training
images (scripts/detection_finetune.py), then frozen: eval mode (BatchNorm statistics fixed) and
requires_grad = False for every parameter, so it is never updated during compression training.

  y = P(x),  y^ = P(x^),   L_task = || y - y^ ||_2^2                                      (Eq. 8)
y is the raw output of the detection head = per pyramid level the box-regression (DFL) logits and the
class logits, concatenated (shape [N, 4*reg_max + n_cls, h_l, w_l] for l = P3, P4, P5).  The squared error
is averaged over all elements of each level and the three levels are averaged (a scale-free mean squared
error, so beta has the same meaning for any image size).  y is computed from the original x without
gradient; the gradient reaches the codec only through x^.  Images are resized to res x res (640, the
resolution at which the detector is fine-tuned and evaluated, Sec. 5.5) before the detector.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_yolo(weights):
    try:
        from ultralytics import YOLO
    except ImportError as e:  # pragma: no cover
        raise ImportError('L_task / detection needs the ultralytics package (pip install -r requirements.txt)') from e
    return YOLO(weights)


class FrozenDetector(nn.Module):
    def __init__(self, weights, res=640):
        super().__init__()
        y = _load_yolo(weights)
        self.net = y.model
        self.res = int(res)
        self.names = dict(y.names)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.head = self.net.model[-1]          # ultralytics Detect module
        self._feats = None
        self.head.register_forward_pre_hook(self._grab)

    def _grab(self, mod, inp):
        self._feats = [t for t in inp[0]]

    def train(self, mode=True):               # the detector always stays in eval mode
        return super().train(False)

    def head_outputs(self, x):
        """x: [N,3,H,W] in [0,1] -> list of raw head maps (box-regression logits ++ class logits)."""
        if x.shape[-2:] != (self.res, self.res):
            x = F.interpolate(x, size=(self.res, self.res), mode='bilinear', align_corners=False)
        self._feats = None
        self.net(x)
        f = self._feats
        h = self.head
        return [torch.cat((h.cv2[i](f[i]), h.cv3[i](f[i])), 1) for i in range(h.nl)]


def task_loss(det, x, x_hat):
    """L_task of Eq. 8 (mean squared error between head outputs on x and on x_hat)."""
    with torch.no_grad():
        y = det.head_outputs(x)
    yh = det.head_outputs(x_hat.clamp(0, 1))
    return sum(F.mse_loss(a, b) for a, b in zip(yh, y)) / len(y)
