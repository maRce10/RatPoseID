"""One pass over the video frames: silhouette measures and DINOv2 embeddings (appearance and motion streams) of a crop
centred on the rat, as dino_rasgos.py and silueta.py of the research pipeline."""
import numpy as np, cv2
from features import silhouette_frame, crop_centres

MEAN = np.array([.485, .456, .406], np.float32).reshape(1, 3, 1, 1); SD = np.array([.229, .224, .225], np.float32).reshape(1, 3, 1, 1)
R = 112


def _emb(sess, x):
    t = (x.transpose(0, 3, 1, 2).astype(np.float32) / 255 - MEAN) / SD
    return sess.run(None, {"image": t})[0]


def interpolate(Z, done):
    """frames without embeddings (done False) get a linear interpolation of the nearest frames with them"""
    t = np.flatnonzero(done)
    if len(t) == len(Z) or len(t) == 0: return Z
    if len(t) == 1: Z[:] = Z[t[0]]; return Z
    n = len(Z); i = np.clip(np.searchsorted(t, np.arange(n), side="right") - 1, 0, len(t) - 2); a, b = t[i], t[i + 1]
    w = np.clip((np.arange(n) - a) / np.maximum(b - a, 1), 0, 1)[:, None].astype(np.float32)
    return (Z[a].astype(np.float32) * (1 - w) + Z[b].astype(np.float32) * w).astype(np.float16)


def video_pass(frames, P, sess, batch=32, every=1, progress=None, cancel=None):
    """frames: iterator of BGR frames; P: filtered tracks (frames, 14, 3). Returns S (frames, 12) and Z (frames, 3072) float16.
    every: embeddings only every so many frames (and the last), the others interpolated (faster)"""
    n = len(P); sx = np.nanmedian(P[:, :, 0], 1); sy = np.nanmedian(P[:, :, 1], 1); cx, cy = crop_centres(P)
    S = np.full((n, 12), np.nan, np.float32); Z = np.zeros((n, 3072), np.float16)
    crops = {}; prev = None; i = 0; done = np.zeros(n, bool); app, mot, idx = [], [], []
    def flush():
        if idx:
            a, m = _emb(sess, np.stack(app)), _emb(sess, np.stack(mot)); Z[idx] = np.c_[a, m].astype(np.float16); app.clear(); mot.clear(); idx.clear()
    def emit(t, last):                                             # embeddings of frame t, when frames up to t+2 are read
        if t % every and t != last: return
        done[t] = True
        q = lambda k: crops[min(max(t + k, 0), last)].astype(np.int16)
        mv = np.clip(np.stack([abs(q(0) - q(-2)), abs(q(2) - q(0)), abs(q(2) - q(-2))], 2) * 4, 0, 255).astype(np.uint8)
        app.append(np.repeat(crops[t][..., None], 3, 2)); mot.append(mv); idx.append(t)
        if len(idx) == batch: flush()
    for fr in frames:
        if i >= n: break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        S[i] = silhouette_frame(g, prev, sx[i], sy[i]); prev = g
        gp = cv2.copyMakeBorder(g, R, R, R, R, cv2.BORDER_CONSTANT, 0); x0, y0 = int(cx[i]), int(cy[i]); crops[i] = gp[y0:y0 + 2 * R, x0:x0 + 2 * R]
        if i >= 2:
            emit(i - 2, n - 1)
            crops.pop(i - 5, None)
        i += 1
        if progress and i % 64 == 0: progress(i, n)
        if cancel and cancel(): return None, None
    last = i - 1
    for t in range(max(i - 2, 0), i): emit(t, last)
    flush()
    return S[:i], interpolate(Z[:i], done[:i])
