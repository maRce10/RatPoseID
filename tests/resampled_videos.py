"""Same clip at its original format, at 1280x720 and 60 frames/s, and at 25 frames/s: the results should be close.
python tests/resampled_videos.py <folder with orig.mp4, hd60.mp4, fps25.avi> (app environment)"""
import sys, os, time, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine")); import analyze
d = sys.argv[1]; M = os.path.join(os.path.dirname(__file__), "..", "models")
lab = analyze.LAB_ARENA; sc = lambda f: dict(lab, points=[[x * f[0], y * f[1]] for x, y in lab["points"]])
V = {os.path.join(d, "orig.mp4"): sc((1, 1)), os.path.join(d, "hd60.mp4"): sc((1280 / 852, 720 / 480)), os.path.join(d, "fps25.avi"): sc((1, 1))}
t = time.time(); r = analyze.analyze(list(V), os.path.join(d, "out"), M, calibration=V, table_format="csv"); print(r, f"{time.time() - t:.0f} s")
s = pd.read_csv(os.path.join(d, "out", "summary.csv")); print(s.T.to_string())
T = {k: pd.read_csv(os.path.join(d, "out", "per_video", k + "_timeline.csv")) for k in ("orig", "hd60", "fps25")}
for k in ("hd60", "fps25"):
    n = min(len(T[k]), len(T["orig"])); print(k, "same behavior as the original in", round((T[k].behavior[:n] == T["orig"].behavior[:n]).mean(), 3), "of the windows")
