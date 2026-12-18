"""Window features from the tracked points (H, C), the silhouette (P) and DINOv2 (N), as in the research pipeline."""
import numpy as np, pandas as pd, cv2
from scipy.signal import savgol_filter
from v06 import extract_features, create_windows, WINDOW_SIZE, STEP_SIZE
from pose import BODYPARTS


def agg(a, starts, w):
    """mean and sd over a window of w frames centred on each 45-frame window"""
    n = len(a); c = np.vstack([np.zeros(a.shape[1]), np.cumsum(a, 0)]); c2 = np.vstack([np.zeros(a.shape[1]), np.cumsum(a * a, 0)])
    m = starts + WINDOW_SIZE // 2; lo = np.clip(m - w // 2, 0, n); hi = np.clip(m + w // 2 + 1, 0, n); k = (hi - lo)[:, None]
    mu = (c[hi] - c[lo]) / k; return mu, np.sqrt(np.maximum((c2[hi] - c2[lo]) / k - mu ** 2, 0))


def pose_features(P):
    """P: filtered tracks (frames, 14, 3). Returns starts, H, C"""
    lik = np.nan_to_num(P[:, :, 2])
    df = pd.DataFrame(P[:, :, :2].reshape(len(P), -1), columns=[f"{b}_{c}" for b in BODYPARTS for c in "xy"])
    df = df.interpolate().bfill().ffill()
    df = pd.DataFrame(savgol_filter(df.values, 7, 2, axis=0), columns=df.columns)
    F, E = extract_features(df); X, St = create_windows(F, E); s = np.arange(len(X)) * STEP_SIZE
    xy = df.values.reshape(len(df), -1, 2)[:len(F)]
    ln = E['scale'] / np.median(E['scale']); sp = np.sqrt(((xy - xy.mean(1, keepdims=True)) ** 2).sum(2)).mean(1); sp = sp / np.median(sp)
    pxv = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=2).mean(1)] / np.median(E['scale'])
    ex = np.c_[ln, sp, pxv, E['centroid_speed'], E['overall_speed'], E['rel_speed'], E['elongation'], np.abs(E['body_angular_vel']), lik[:len(F)].mean(1)]
    H = np.c_[X.mean(1), X.std(1), X.min(1), X.max(1), St]
    C = np.c_[tuple(np.c_[agg(ex, s, w)] for w in (45, 91, 151, 301))]
    return s, H.astype('f4'), C.astype('f4')


def silhouette_frame(g, prev, cx, cy, R=110):
    """12 silhouette and pixel-motion measures of one frame (grey), crop centred on the rat"""
    H_, W_ = g.shape; v = np.full(12, np.nan)
    if not (np.isfinite(cx) and np.isfinite(cy)): return v
    x0, y0 = int(np.clip(cx - R, 0, W_ - 1)), int(np.clip(cy - R, 0, H_ - 1)); c = g[y0:y0 + 2 * R, x0:x0 + 2 * R]
    _, m = cv2.threshold(cv2.GaussianBlur(c, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        j = 1 + np.argmax(st[1:, 4]); mk = (lab == j).astype(np.uint8); cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); ct = max(cs, key=cv2.contourArea)
        a = st[j, 4]; hull = cv2.contourArea(cv2.convexHull(ct)); per = cv2.arcLength(ct, True)
        (_, (w1, w2), _) = cv2.minAreaRect(ct); dt = cv2.distanceTransform(mk, cv2.DIST_L2, 5)
        ma, mi = (cv2.fitEllipse(ct)[1] if len(ct) >= 5 else (np.nan, np.nan))
        v[:9] = [a, a / max(hull, 1), per ** 2 / max(a, 1), max(w1, w2), min(w1, w2), max(ma, mi), min(ma, mi), dt.max(), c[mk > 0].mean()]
        if prev is not None:
            p = prev[y0:y0 + 2 * R, x0:x0 + 2 * R]
            if p.shape == c.shape:
                dm = cv2.dilate(mk, np.ones((7, 7), np.uint8)) > 0; df = cv2.absdiff(c, p).astype(np.float32)
                v[9] = df[dm].mean(); v[10] = (df[dm] > 12).mean(); hd = dt > 0.5 * dt.max(); v[11] = df[dm & ~hd].mean() - df[hd].mean() if hd.any() else np.nan
    return v


def silhouette_features(S, s):
    S = pd.DataFrame(S).interpolate().bfill().ffill().values
    med = np.nanmedian(S[:, [0, 3, 4, 5, 6, 7, 8]], 0); S[:, [0, 3, 4, 5, 6, 7, 8]] /= med
    S = np.c_[S, S[:, 4] / S[:, 3], S[:, 6] / S[:, 5], np.log1p(S[:, 9:11])]
    return np.c_[tuple(np.c_[agg(S, s, w)] for w in (45, 151, 451))].astype('f4')


def crop_centres(P):
    """centre of the 224 crops for DINOv2: median of the points, gaps filled, 15-frame running median"""
    f = lambda a: pd.Series(np.nanmedian(a, 1)).interpolate().bfill().ffill().rolling(15, center=True, min_periods=1).median().values
    return f(P[:, :, 0]), f(P[:, :, 1])


def image_features(Z, s, pca):
    """Z: DINOv2 (frames, 2*1536) appearance and motion; pca: two fitted PCA (32 each)"""
    W = Z.shape[1] // 2; f = np.c_[pca[0].transform(Z[:, :W]), pca[1].transform(Z[:, W:])]
    return np.c_[tuple(np.c_[agg(f, s, w)] for w in (15, 45, 151))].astype('f4')
