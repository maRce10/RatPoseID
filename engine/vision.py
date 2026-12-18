"""One pass over the video frames: silhouette measures and DINOv2 embeddings (appearance and motion streams) of a crop
centred on the rat, as dino_rasgos.py and silueta.py of the research pipeline."""
import numpy as np, cv2
from features import silhouette_frame, crop_centres

MEAN = np.array([.485, .456, .406], np.float32).reshape(1, 3, 1, 1); SD = np.array([.229, .224, .225], np.float32).reshape(1, 3, 1, 1)
R = 112


def _emb(sess, x):
    t = (x.transpose(0, 3, 1, 2).astype(np.float32) / 255 - MEAN) / SD
    return sess.run(None, {"image": t})[0]


def video_pass(frames, P, sess, batch=32, progress=None, cancel=None):
    """frames: iterator of BGR frames; P: filtered tracks (frames, 14, 3). Returns S (frames, 12) and Z (frames, 3072) float16"""
    n = len(P); sx = np.nanmedian(P[:, :, 0], 1); sy = np.nanmedian(P[:, :, 1], 1); cx, cy = crop_centres(P)
    S = np.full((n, 12), np.nan, np.float32); Z = np.zeros((n, 3072), np.float16)
    crops = {}; prev = None; i = 0; done = 0; app, mot, idx = [], [], []
    def flush():
        if idx:
            a, m = _emb(sess, np.stack(app)), _emb(sess, np.stack(mot)); Z[idx] = np.c_[a, m].astype(np.float16); app.clear(); mot.clear(); idx.clear()
    def emit(t, last):                                             # embeddings of frame t, when frames up to t+2 are read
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
    return S[:i], Z[:i]
