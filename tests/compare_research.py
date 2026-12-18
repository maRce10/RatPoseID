"""Checks the program engine against the research pipeline on labelled clips: features, probabilities and behaviors.
python tests/compare_research.py <n clips> (DeepLabCut environment, research data on this computer)"""
import sys, os, glob, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
import pose, vision, classify
B = '/home/m/Dropbox/Projects/CIN-2/videos/'; E = '/home/m/Dropbox/Projects/rat_behavior_classification/experiments/2026-12-11_arboles_vs_lstm/'
M = classify.load_model('models/behavior.joblib'); ds = pose.session('models/dino.onnx'); ps = pose.session('models/pose.onnx')
import re, unicodedata
def cl(n): n = re.sub(r"dlc.*", "", unicodedata.normalize('NFC', n.lower())); return n.replace(" ", "").replace("-", "").replace("_", "").replace("ó", "")
V = sorted(glob.glob(B + '*.mp4'))[::9][:int(sys.argv[1])]
for v in V:
    k = cl(os.path.basename(v)[:-4]); t = time.time()
    Pd = pd.read_csv(glob.glob(v[:-4] + 'DLC*_filtered.csv')[0], header=[0, 1, 2], index_col=0).values.reshape(-1, 14, 3)
    Po = pose.median_filter(pose.track(v, ps)); t1 = time.time()
    S, Z = vision.video_pass(v, Po, ds); t2 = time.time()
    s, X = classify.windows(Po, S, Z, M); p, y = classify.predict(X, M)
    Zr = np.load(E + 'dino/' + k + '.npy').astype('f4'); Sr = np.load(E + 'silueta/' + k + '.npy')
    print(k, f'pose {t1-t:.0f}s, images {t2-t1:.0f}s, frames {len(Po)}', '| pose vs DLC max px', np.abs(Po[:, :, :2] - Pd[:, :, :2]).max().round(4),
          '| silhouette max diff', np.nanmax(np.abs(S - Sr)).round(4), '| DINO corr', np.corrcoef(Z.astype('f4').ravel()[::97], Zr.ravel()[::97])[0, 1].round(5), flush=True)
    # same with the research features, to see the effect of the small differences on the behaviors
    s2, X2 = classify.windows(Pd, Sr, Zr, M); p2, y2 = classify.predict(X2, M)
    print('   windows', len(y), '| behavior agreement program vs research features', (y == y2).mean().round(4), '| max prob diff', np.abs(p - p2).max().round(4), flush=True)
