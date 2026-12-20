"""Behavior of each 1.5 s window (every 1/6 s): trees on the window features, then smoothing with a hidden Markov model."""
import numpy as np, joblib
from features import pose_features, silhouette_features, image_features


class _PCA:
    def __init__(s, d): s.m, s.c = d["mean"], d["components"]
    def transform(s, x): return (x - s.m) @ s.c.T


def load_model(path):
    b = joblib.load(path); b["pca_obj"] = [_PCA(d) for d in b["pca"]]; return b


def viterbi(p, pri, A):
    e = np.log(p / pri + 1e-6); n = len(p); k = len(pri); b = np.zeros((n, k), int); s = np.log(pri) + e[0]
    for i in range(1, n):
        T = s[:, None] + A; b[i] = T.argmax(0); s = T.max(0) + e[i]
    o = np.zeros(n, int); o[-1] = s.argmax()
    for i in range(n - 1, 0, -1): o[i - 1] = b[i, o[i]]
    return o


def windows(P, S, Z, model):
    """features of every window: returns starts (frame of the window start), X"""
    s, H, C = pose_features(P)
    m = len(s); PP = silhouette_features(S, s); N = image_features(Z.astype('f4'), s, model["pca_obj"])
    return s, np.hstack([H[:m], C[:m], PP[:m], N[:m]])


def predict(X, model):
    """probabilities (windows, 5) averaged over the trees of the 4 models, and the smoothed behavior (index)"""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):        # one thread: with many (OpenMP) it can be hundreds of times slower when the processor is busy
        p = np.mean([m.predict_proba(X) for m in model["models"]], 0)
    q = p * np.r_[1, model["grooming_weight"], 1, 1, 1]; q = q / q.sum(1, keepdims=True)
    return p, viterbi(q, model["prior"], model["log_transition"])
