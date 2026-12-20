"""RatPoseID engine: from videos to behaviors, episodes and distance moved.

analyze(videos, out_dir, model_dir, ...) writes, in English:
  summary.<xlsx|csv>   one row per video: time, share and number of episodes of each behavior, distance moved
  by_bin.<xlsx|csv>    the same in bins (one minute by default)
  per_video/<video>_timeline.csv   behavior every 1/6 s with the probability of each behavior
  per_video/<video>_episodes.csv   each episode: behavior, start, end, duration
  per_video/<video>_points.csv     (optional) tracked body points, in the DeepLabCut format
"""
import os, json, time, datetime, numpy as np, pandas as pd, cv2
import pose, vision, classify

FPS = 30.0; HEIGHT = 480
BEHAVIORS = ["Locomotion", "Grooming", "Immobility", "Rearing", "Resting"]
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv")
# calibration of the arena of the training videos (50 x 50 cm floor, 852 x 480 frames); see the research site
LAB_ARENA = dict(mode="box", points=[[243, 60], [610, 60], [610, 428], [243, 428]], width_cm=50, height_cm=50, frame_size=[852, 480])


class Cancelled(Exception):
    pass


def video_info(path):
    c = cv2.VideoCapture(path)
    if not c.isOpened(): return None
    info = dict(fps=c.get(cv2.CAP_PROP_FPS) or 0, n=int(c.get(cv2.CAP_PROP_FRAME_COUNT)), w=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    ok, _ = c.read(); c.release()
    if not ok or info["w"] == 0: return None
    if not info["fps"] or info["fps"] > 1000: info["fps"] = FPS
    info["duration_s"] = info["n"] / info["fps"]; return info


def check_videos(paths):
    """table with what the program will do with each video (format, frame rate, size)"""
    rows = []
    for p in paths:
        i = video_info(p)
        if i is None: rows.append(dict(video=p, ok=False, note="cannot be read")); continue
        notes = []
        if abs(i["fps"] - FPS) > .5: notes.append(f"{i['fps']:.1f} frames/s, analyzed at 30")
        if i["h"] != HEIGHT: notes.append(f"{i['w']}x{i['h']}, analyzed at height 480")
        if i["duration_s"] < 10: rows.append(dict(video=p, ok=False, note="shorter than 10 s", **i)); continue
        rows.append(dict(video=p, ok=True, note="; ".join(notes), **i))
    return pd.DataFrame(rows)


def frames(path, max_frames=None):
    """frames at 30 frames/s and 480 pixels high, whatever the video's frame rate and size"""
    c = cv2.VideoCapture(path); fps = c.get(cv2.CAP_PROP_FPS) or FPS
    if fps > 1000: fps = FPS
    step = fps / FPS; same = abs(fps - FPS) <= .5; k = 0; j = -1; fr = None
    while max_frames is None or k < max_frames:
        want = k if same else int(round(k * step))
        while j < want:
            ok, fr = c.read(); j += 1
            if not ok: c.release(); return
        if fr.shape[0] != HEIGHT: fr = cv2.resize(fr, (int(round(fr.shape[1] * HEIGHT / fr.shape[0])), HEIGHT), interpolation=cv2.INTER_AREA)
        yield fr; k += 1
    c.release()


def to_cm(x, y, cal):
    if cal["mode"] == "line": return x / cal["px_per_cm"], y / cal["px_per_cm"]
    if "homography" not in cal:
        cal["homography"] = cv2.getPerspectiveTransform(np.float32(cal["points"]), np.float32([[0, 0], [cal["width_cm"], 0], [cal["width_cm"], cal["height_cm"]], [0, cal["height_cm"]]])).tolist()
    p = cv2.perspectiveTransform(np.float32(np.c_[x, y])[None], np.float32(cal["homography"]))[0]; return p[:, 0], p[:, 1]


def position(P, lik=.6):
    """centre of the rat (mean of Spine_1, Center and Spine_2 where reliable), gaps filled, 5-frame median"""
    j = [pose.BODYPARTS.index(b) for b in ("Spine_1", "Center", "Spine_2")]; ok = P[:, j, 2] > lik
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning); x = np.nanmean(np.where(ok, P[:, j, 0], np.nan), 1); y = np.nanmean(np.where(ok, P[:, j, 1], np.nan), 1)
    sm = lambda a: pd.Series(a).interpolate().bfill().ffill().rolling(5, center=True, min_periods=1).median().values
    return sm(x), sm(y), float(ok.any(1).mean())


def frame_labels(starts, y, n):
    """behavior of every frame: each 45-frame window labels its central 5 frames; the ends take the nearest window"""
    lab = np.full(n, -1); c = starts + 20
    for a, b in zip(c, y): lab[a:a + 5] = b
    if len(c): lab[:c[0]] = y[0]; lab[c[-1] + 5:] = y[-1]
    return lab


def episodes(lab):
    e = np.flatnonzero(np.diff(lab)) + 1; a = np.r_[0, e]; b = np.r_[e, len(lab)]
    return pd.DataFrame(dict(behavior=[BEHAVIORS[lab[i]] for i in a], start_s=a / FPS, end_s=b / FPS, duration_s=(b - a) / FPS))


def points_table(P, scale):
    cols = pd.MultiIndex.from_tuples([("RatPoseID", b, c) for b in pose.BODYPARTS for c in ("x", "y", "likelihood")], names=["scorer", "bodyparts", "coords"])
    Q = P.copy(); Q[:, :, :2] /= scale
    return pd.DataFrame(Q.reshape(len(Q), -1), columns=cols)


def write_table(df, path, fmt):
    if fmt == "xlsx": df.to_excel(path + ".xlsx", index=False)
    else: df.to_csv(path + ".csv", index=False)


class Engine:
    def __init__(self, model_dir, threads=0, device="auto"):
        """device: "auto" (graphics card if there is a usable one and it is faster) or "cpu" """
        rng = np.random.RandomState(0)
        self.pose = pose.session(os.path.join(model_dir, "pose.onnx"), threads, device=device,
                                 probe={"image:0": rng.uniform(0, 255, (4, HEIGHT, 852, 3)).astype(np.float32)})
        self.dino = pose.session(os.path.join(model_dir, "dino.onnx"), threads, device=device,
                                 probe={"image": rng.randn(16, 3, 224, 224).astype(np.float32)})
        self.model = classify.load_model(os.path.join(model_dir, "behavior.joblib"))
        self.image_every = int(self.model.get("image_every", 1))   # image network every so many frames (others interpolated)
        d = {pose.device_name(self.pose), pose.device_name(self.dino)}
        self.device = d.pop() if len(d) == 1 else "mixed"      # "cuda", "directml", "cpu" or "mixed" (card for one of the two networks)

    def video(self, path, max_seconds=None, progress=None, cancel=None):
        """tracks, behaviors and position of one video; progress(fraction, stage)"""
        info = video_info(path); scale = HEIGHT / info["h"]
        n = int(info["duration_s"] * FPS) if max_seconds is None else int(min(info["duration_s"], max_seconds) * FPS)
        P = pose.track(frames(path, n), n, self.pose, progress=lambda i, m: progress and progress(.5 * i / m, "points"), cancel=cancel)
        if P is None: raise Cancelled()
        n = len(P); P = pose.median_filter(P)
        S, Z = vision.video_pass(frames(path, n), P, self.dino, every=self.image_every, progress=lambda i, m: progress and progress(.5 + .5 * i / m, "images"), cancel=cancel)
        if S is None: raise Cancelled()
        s, X = classify.windows(P, S, Z, self.model); p, y = classify.predict(X, self.model)
        return dict(P=P, starts=s, prob=p, y=y, n=n, scale=scale, info=info)


def summarize(name, r, cal, bin_s):
    """rows of the summary and of the bins of one video"""
    n = r["n"]; lab = frame_labels(r["starts"], r["y"], n); ep = episodes(lab)
    x, y, good = position(r["P"]); x, y = x / r["scale"], y / r["scale"]; unit = "px"
    if cal is not None: x, y = to_cm(x, y, cal); unit = "cm"
    i = np.arange(0, n, 5); d = np.r_[0, np.hypot(np.diff(x[i]), np.diff(y[i]))]          # path summed at 6 positions per second
    dist = np.zeros(n); dist[i] = d; dur = n / FPS
    row = dict(video=name, analyzed_min=round(dur / 60, 2))
    for k, b in enumerate(BEHAVIORS):
        row[f"{b}_s"] = round((lab == k).sum() / FPS, 1); row[f"{b}_pct"] = round(100 * (lab == k).mean(), 1); row[f"{b}_episodes"] = int((ep.behavior == b).sum())
    row[f"distance_{unit}"] = round(dist.sum(), 1); row[f"{unit}_per_min"] = round(dist.sum() / dur * 60, 1)
    row.update(frames_with_tracking=round(good, 3), video_fps=round(r["info"]["fps"], 2), video_size=f"{r['info']['w']}x{r['info']['h']}")
    bins = []; t = np.arange(n) / FPS; b_ = (t // bin_s).astype(int)
    for k in range(b_.max() + 1):
        m = b_ == k; br = dict(video=name, bin=k + 1, start_min=round(k * bin_s / 60, 2), end_min=round(min((k + 1) * bin_s, dur) / 60, 2))
        for j, b in enumerate(BEHAVIORS): br[f"{b}_s"] = round((lab[m] == j).sum() / FPS, 1)
        br[f"distance_{unit}"] = round(dist[m].sum(), 1); bins.append(br)
    tl = pd.DataFrame(dict(start_s=(r["starts"] + 20) / FPS, end_s=(r["starts"] + 25) / FPS, behavior=[BEHAVIORS[k] for k in r["y"]]))
    for k, b in enumerate(BEHAVIORS): tl[f"prob_{b}"] = r["prob"][:, k].round(3)
    return row, bins, tl, ep


def analyze(videos, out_dir, model_dir, calibration=None, bin_s=60, max_seconds=None, table_format="xlsx", save_points=False,
            progress=None, cancel=None, engine=None, device="auto"):
    """videos: list of paths. calibration: None (distance in pixels), a dict (one for all videos) or {video path: dict}.
    progress(i, n, message) with i/n the overall fraction. Returns a dict with what was done."""
    os.makedirs(os.path.join(out_dir, "per_video"), exist_ok=True)
    t0 = time.time(); eng = engine or Engine(model_dir, device=device); S, B, errors = [], [], []
    if progress: progress(0, 1, "device: " + eng.device)
    info = {v: video_info(v) for v in videos}; tot = sum(min(i["duration_s"], max_seconds or 1e12) for i in info.values() if i) or 1; done = 0
    for v in videos:
        name = os.path.splitext(os.path.basename(v))[0]; i = info[v]
        if i is None: errors.append(dict(video=name, error="cannot be read")); continue
        d = min(i["duration_s"], max_seconds or 1e12)
        def pr(f, stage, d=d, name=name):
            if cancel and cancel(): raise Cancelled()
            if progress: progress((done + f * d) / tot, 1, f"{name}: " + {"points": "body points", "images": "images and behaviors"}[stage])
        try:
            r = eng.video(v, max_seconds, pr, cancel)
            cal = calibration.get(v) if isinstance(calibration, dict) and "mode" not in calibration else calibration
            row, bins, tl, ep = summarize(name, r, cal, bin_s)
            row["calibration"] = "none (distance in pixels)" if cal is None else cal.get("name", cal["mode"])
            S.append(row); B += bins
            tl.to_csv(os.path.join(out_dir, "per_video", name + "_timeline.csv"), index=False)
            ep.to_csv(os.path.join(out_dir, "per_video", name + "_episodes.csv"), index=False)
            if save_points: points_table(r["P"], r["scale"]).to_csv(os.path.join(out_dir, "per_video", name + "_points.csv"))
        except Cancelled:
            raise
        except Exception as e:
            import traceback; errors.append(dict(video=name, error=f"{e}")); traceback.print_exc()
        done += d
        if S: write_table(pd.DataFrame(S), os.path.join(out_dir, "summary"), table_format); write_table(pd.DataFrame(B), os.path.join(out_dir, "by_bin"), table_format)
    if errors: write_table(pd.DataFrame(errors), os.path.join(out_dir, "errors"), table_format)
    with open(os.path.join(out_dir, "about_these_results.txt"), "w", encoding="utf-8") as fh:
        fh.write(ABOUT.format(date=datetime.date.today().isoformat(), bin=bin_s / 60))
    return dict(n_videos=len(videos), n_ok=len(S), errors=errors, device=eng.device, minutes=(time.time() - t0) / 60)


ABOUT = """Results of RatPoseID ({date})

Behaviors: Locomotion, Grooming, Immobility (still, upright and alert), Rearing, Resting (lying down).
The program tracks 14 body points, describes each 1.5-s window every 1/6 s (body points, silhouette and an image network),
classifies it with decision trees and smooths the sequence. Each window labels the 1/6 s at its centre.

summary: one row per video. <behavior>_s = seconds, _pct = percent of the analyzed time, _episodes = number of episodes
  (an episode is a continuous stretch of the same behavior). distance = path of the centre of the rat (mean of the three
  spine points), measured 6 times per second; in cm if a calibration was used, otherwise in pixels.
  frames_with_tracking = share of frames where the spine points were found reliably.
by_bin: the same in bins of {bin:g} min.
per_video/<video>_timeline.csv: behavior of every 1/6 s and the probability of each behavior.
per_video/<video>_episodes.csv: every episode with its start, end and duration in seconds.

The model was trained with videos filmed from above, of white rats on a dark floor (30 frames/s, 852 x 480 pixels).
Performance in new rats (cross-validation by rat): see the website. Grooming time is slightly underestimated and short
grooming bouts can be missed: check grooming results by eye when they matter.
"""
