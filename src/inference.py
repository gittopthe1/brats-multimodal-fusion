"""滑窗推理：重叠 Patch 高斯加权拼接，可选翻转 TTA。"""
import numpy as np
import torch
import torch.nn.functional as F


def _gaussian_weight(patch, sigma_scale=0.125):
    coords = [np.linspace(-1, 1, patch) ** 2] * 3
    dist = coords[0][:, None, None] + coords[1][None, :, None] + coords[2][None, None, :]
    w = np.exp(-dist / (2 * sigma_scale ** 2 * 4))
    return w.astype(np.float32)


def _starts(size, patch, stride):
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


@torch.no_grad()
def sliding_window_predict(model, image, patch=128, overlap=0.5, device='cpu',
                           num_classes=4, tta=False):
    """image: np.float32 [4,D,H,W] -> pred label np.uint8 [D,H,W]。"""
    model.eval()
    flips = [(False, False, False)]
    if tta:
        flips += [(True, False, False), (False, True, False), (False, False, True),
                  (True, True, False), (True, False, True), (False, True, True),
                  (True, True, True)]
    prob_sum = None
    for flip in flips:
        img = image
        for axis, do in enumerate(flip):
            if do:
                img = np.flip(img, axis=axis + 1)
        img = np.ascontiguousarray(img)
        prob = _predict_once(model, img, patch, overlap, device, num_classes)
        for axis, do in enumerate(flip):
            if do:
                prob = np.flip(prob, axis=axis + 1)
        prob = np.ascontiguousarray(prob)
        prob_sum = prob if prob_sum is None else prob_sum + prob
    return prob_sum.argmax(axis=0).astype(np.uint8)


def _predict_once(model, image, patch, overlap, device, num_classes):
    _, d, h, w = image.shape
    pad = [(0, 0)] + [(0, max(0, patch - s)) for s in (d, h, w)]
    img = np.pad(image, pad) if any(p[1] for p in pad) else image
    pd, ph, pw = img.shape[1:]
    stride = max(1, int(patch * (1 - overlap)))
    weight = _gaussian_weight(patch)
    prob = np.zeros((num_classes, pd, ph, pw), dtype=np.float32)
    wsum = np.zeros((pd, ph, pw), dtype=np.float32)
    for z in _starts(pd, patch, stride):
        for y in _starts(ph, patch, stride):
            for x in _starts(pw, patch, stride):
                crop = img[:, z:z + patch, y:y + patch, x:x + patch]
                tensor = torch.from_numpy(crop[None]).to(device)
                with torch.autocast(device_type='cuda', enabled=(device == 'cuda')):
                    logits = model(tensor)
                p = F.softmax(logits.float(), dim=1)[0].cpu().numpy()
                prob[:, z:z + patch, y:y + patch, x:x + patch] += p * weight[None]
                wsum[z:z + patch, y:y + patch, x:x + patch] += weight
    prob /= np.maximum(wsum[None], 1e-8)
    return prob[:, :d, :h, :w]
