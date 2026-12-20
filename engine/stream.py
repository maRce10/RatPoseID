"""Single pass over the video: body points, silhouette measures and DINOv2 embeddings from one reading of each frame, with the
video decoded in a separate thread while the networks run. Gives exactly the same result as pose.track + pose.median_filter +
vision.video_pass (two readings), because every step only looks a few frames ahead: the 5-frame median filter of the points
(2 frames) and the 15-frame running median of the crop centre (7 frames), so frame t is final once the points of t+9 are known."""
import threading, queue, numpy as np, pandas as pd, cv2
from scipy.signal import medfilt
import pose
from features import silhouette_frame
from vision import _emb, interpolate, R

AHEAD = 9          # 2 (median filter) + 7 (running median of the crop centre)


def _reader(frames, q, stop):
    try:
        for fr in frames:
            if stop.is_set(): break
            q.put(fr)
    finally:
        q.put(None)


def run(frames, n, pose_sess, dino_sess, batch_pose=8, batch_img=32, every=1, progress=None, cancel=None):
    """frames: iterator of BGR frames (at most n). Returns P (filtered points, frames x 14 x 3), S (frames x 12), Z (frames x 3072)
    or None if cancelled."""
    q = queue.Queue(maxsize=64); stop = threading.Event()
    th = threading.Thread(target=_reader, args=(frames, q, stop), daemon=True); th.start()
    raw = np.zeros((n, len(pose.BODYPARTS), 3)); Pf = raw.copy()
    cx = np.full(n, np.nan); cy = np.full(n, np.nan)
    S = np.full((n, 12), np.nan, np.float32); Z = np.zeros((n, 3072), np.float16); done = np.zeros(n, bool)
    gray, crops = {}, {}; rgb = []; k = 0; t_img = 0; t_emit = 0; prev = None
    app, mot, idx = [], [], []

    def flush():
        if idx:
            a, m = _emb(dino_sess, np.stack(app)), _emb(dino_sess, np.stack(mot)); Z[idx] = np.c_[a, m].astype(np.float16)
            app.clear(); mot.clear(); idx.clear()

    def emit(t, last):
        if t % every and t != last: return
        done[t] = True
        g = lambda j: crops[min(max(t + j, 0), last)].astype(np.int16)
        mv = np.clip(np.stack([abs(g(0) - g(-2)), abs(g(2) - g(0)), abs(g(2) - g(-2))], 2) * 4, 0, 255).astype(np.uint8)
        app.append(np.repeat(crops[t][..., None], 3, 2)); mot.append(mv); idx.append(t)
        if len(idx) == batch_img: flush()

    def finalize(upto, ended):
        """filtered points and crop centres of frames t_img..upto-1, then their silhouettes, crops and embeddings"""
        nonlocal t_img, t_emit, prev
        if upto <= t_img: return
        lo = max(0, t_img - 7 - 2); hi = k if ended else min(k, upto + 7 + 2)
        seg = raw[lo:hi]; f = seg.copy()
        for j in range(seg.shape[1]):
            for c in (0, 1): f[:, j, c] = medfilt(seg[:, j, c], 5)   # zero padding at the ends: only true video ends are used
        a, b = max(t_img, lo), upto
        Pf[a:b] = f[a - lo:b - lo]
        med = lambda c: pd.Series(np.nanmedian(f[:, :, c], 1)).interpolate().bfill().ffill().rolling(15, center=True, min_periods=1).median().values
        mx, my = med(0), med(1); cx[a:b] = mx[a - lo:b - lo]; cy[a:b] = my[a - lo:b - lo]
        for t in range(a, b):
            g = gray.pop(t); sx = np.nanmedian(Pf[t, :, 0]); sy = np.nanmedian(Pf[t, :, 1])
            S[t] = silhouette_frame(g, prev, sx, sy); prev = g
            gp = cv2.copyMakeBorder(g, R, R, R, R, cv2.BORDER_CONSTANT, 0); x0, y0 = int(cx[t]), int(cy[t]); crops[t] = gp[y0:y0 + 2 * R, x0:x0 + 2 * R]
            while t_emit <= t - 2: emit(t_emit, n_last); crops.pop(t_emit - 3, None); t_emit += 1
        t_img = b

    def run_pose():
        nonlocal k
        x = np.stack(rgb).astype(np.float32); pp, lr = pose_sess.run(None, {"image:0": x}); raw[k:k + len(rgb)] = pose.decode(pp, lr)
        k += len(rgb); rgb.clear()

    n_last = n - 1; i = 0
    try:
        while True:
            fr = q.get()
            if fr is None or i >= n: break
            gray[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); rgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)); i += 1
            if len(rgb) == batch_pose:
                run_pose(); finalize(k - AHEAD, False)
                if progress: progress(k, n)
                if cancel and cancel(): return None
        if rgb: run_pose()
        n_last = k - 1
        finalize(k, True)
        for t in range(t_emit, k): emit(t, n_last)
        flush()
    finally:
        stop.set()
        while th.is_alive():
            try: q.get_nowait()
            except queue.Empty: pass
            th.join(0.05)
    return Pf[:k], S[:k], interpolate(Z[:k], done[:k])
