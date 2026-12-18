"""Trains the behavior model of the program with ALL labelled clips (the research site estimates its performance with
leave-one-rat-out cross-validation: round 10, DINOv2 + trees). Run from the research experiments folder environment:
    CIN_EXTRA=13ohhembrassensdia17clip,17ohhembrassensdia10preclip python train_final.py <experiments folder> <output .joblib>
Saves: PCA of the image features (as arrays), 4 HistGradientBoosting models (seeds 0-3, probabilities averaged), class
priors and transition matrix of the smoothing (HMM), and the Grooming weight g chosen with the cross-validated predictions."""
import os, sys, numpy as np, joblib, sklearn
E, OUT = sys.argv[1], sys.argv[2]; os.chdir(E); sys.path.insert(0, E)
from common import load, agg, CL
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from sklearn.metrics import f1_score
import pandas as pd
D = load()
for d in D:   # silhouette (P), as ronda3.py
    s = np.load(f"silueta/{d['id']}.npy"); s = pd.DataFrame(s).interpolate().bfill().ffill().values
    med = np.nanmedian(s[:, [0, 3, 4, 5, 6, 7, 8]], 0); s[:, [0, 3, 4, 5, 6, 7, 8]] /= med
    s = np.c_[s, s[:, 4] / s[:, 3], s[:, 6] / s[:, 5], np.log1p(s[:, 9:11])]; s = s[:max(d['start']) + 45 + 301]
    d['P'] = np.c_[tuple(np.c_[agg(s, d['start'], w)] for w in (45, 151, 451))].astype('f4')
Z = {d['id']: np.load(f"dino/{d['id']}.npy").astype('f4') for d in D}; W_ = 1536   # image features (N), as ronda4.py
g = np.random.RandomState(0); smp = np.vstack([z[g.choice(len(z), min(600, len(z)), replace=False)] for z in Z.values()])
pc = [PCA(32, random_state=0).fit(smp[:, s]) for s in (slice(0, W_), slice(W_, 2 * W_))]
for d in D:
    z = Z[d['id']]; f = np.c_[pc[0].transform(z[:, :W_]), pc[1].transform(z[:, W_:])]
    d['N'] = np.c_[tuple(np.c_[agg(f, d['start'], w)] for w in (15, 45, 151))].astype('f4')
K = ['H', 'C', 'P', 'N']; X = np.vstack([np.hstack([d[k] for k in K]) for d in D]); y = np.concatenate([d['y'] for d in D])
n = np.bincount(y, minlength=5); w = len(y) / 5 / n
M = [HG(max_iter=200, learning_rate=.06, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=5, max_features=.2, early_stopping=False, random_state=s).fit(X, y, sample_weight=w[y]) for s in range(4)]
t = np.ones((5, 5))
for d in D: mm = np.diff(d['start']) == 5; np.add.at(t, (d['y'][:-1][mm], d['y'][1:][mm]), 1)
pri = n * w; pri = pri / pri.sum(); A = np.log(t / t.sum(1, keepdims=True))
# Grooming weight: the one with the best cross-validated macro F1 (round 10 predictions, 4 seeds)
from analiza8 import viterbi
R = joblib.load('res_ronda10_dino.joblib'); V = [d['id'] for d in D if (0, d['id']) in R]
G = (1, 1.5, 2, 3, 4, 6); sc = {}
for gg in G:
    f = []
    for s in range(4):
        pr = [viterbi((lambda q: q / q.sum(1, keepdims=True))(R[s, v][0] * np.r_[1, gg, 1, 1, 1]), R['start'][v], R[s, v][1], R[s, v][2]) for v in V]
        f.append(f1_score(np.concatenate([R['y'][v] for v in V]), np.concatenate(pr), average='macro'))
    sc[gg] = np.mean(f)
gb = max(sc, key=sc.get); print('Grooming weight', {k: round(v, 3) for k, v in sc.items()}, '->', gb)
joblib.dump(dict(classes=['Locomotion', 'Grooming', 'Immobility', 'Rearing', 'Resting'], features=K, models=M, prior=pri, log_transition=A, grooming_weight=gb,
                 pca=[dict(mean=p.mean_.astype('f4'), components=p.components_.astype('f4')) for p in pc],
                 n_windows=len(y), n_clips=len(D), clips=[d['id'] for d in D], sklearn=sklearn.__version__), OUT, compress=3)
print('saved', OUT, len(D), 'clips', len(y), 'windows', X.shape)
