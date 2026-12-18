"""Body-point tracking with the DeepLabCut ResNet-50 model exported to ONNX (build_models/export_pose.py).
Same result as DeepLabCut 2.3 analyze_videos (argmax of each score map + location refinement), then DeepLabCut's
median filter (filterpredictions, window 5) for the "filtered" tracks."""
import numpy as np, cv2
BODYPARTS = ['Nose', 'Left_ear', 'Right_ear', 'Spine_1', 'Center', 'Spine_2', 'Left_fhip', 'Right_fhip', 'Left_bhip',
             'Right_bhip', 'Tail_base', 'Tail_1', 'Tail_2', 'Tail_tip']
STRIDE, LOCREF_STDEV = 8.0, 7.2801


def session(path, threads=0):
    """ONNX Runtime session: an NVIDIA (CUDA) or DirectML graphics card if this ONNX Runtime has one, otherwise the processor.
    CoreML (macOS) is not used: it cannot compile these models."""
    import onnxruntime as ort
    o = ort.SessionOptions()
    if threads: o.intra_op_num_threads = threads
    gpu = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in ort.get_available_providers()]
    if gpu:
        try: return ort.InferenceSession(path, o, providers=gpu + ["CPUExecutionProvider"])
        except Exception: pass
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def decode(pp, lr):
    """pp (b, h, w, J) probabilities, lr (b, h, w, 2J) -> (b, J, 3) x, y, likelihood"""
    b, h, w, J = pp.shape
    flat = pp.reshape(b, h * w, J); k = flat.argmax(1)                     # (b, J)
    y, x = np.divmod(k, w)
    lr = lr.reshape(b, h, w, J, 2) * LOCREF_STDEV
    bi, ji = np.arange(b)[:, None], np.arange(J)[None]
    off = lr[bi, y, x, ji]                                                 # (b, J, 2) as (dx, dy)
    return np.stack([x * STRIDE + .5 * STRIDE + off[..., 0], y * STRIDE + .5 * STRIDE + off[..., 1], flat[bi, k, ji]], -1)


def track(frames, n, sess, batch=8, progress=None, cancel=None):
    """frames: iterator of BGR frames (n of them). Returns an array (frames, 14, 3) of x, y, likelihood"""
    out, buf = [], []
    def run():
        x = np.stack(buf).astype(np.float32); pp, lr = sess.run(None, {"image:0": x}); out.append(decode(pp, lr)); buf.clear()
    for i, fr in enumerate(frames, 1):
        buf.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if len(buf) == batch:
            run()
            if progress: progress(i, n)
            if cancel and cancel(): return None
    if buf: run()
    return np.concatenate(out) if out else np.zeros((0, len(BODYPARTS), 3))


def median_filter(P, window=5):
    """DeepLabCut filterpredictions (filtertype='median', windowlength=5): scipy medfilt on each x and y column"""
    from scipy.signal import medfilt
    Q = P.copy()
    for j in range(P.shape[1]):
        for c in (0, 1): Q[:, j, c] = medfilt(P[:, j, c], window)
    return Q
