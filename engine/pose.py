"""Body-point tracking with the DeepLabCut ResNet-50 model exported to ONNX (build_models/export_pose.py).
Same result as DeepLabCut 2.3 analyze_videos (argmax of each score map + location refinement), then DeepLabCut's
median filter (filterpredictions, window 5) for the "filtered" tracks."""
import numpy as np, cv2
BODYPARTS = ['Nose', 'Left_ear', 'Right_ear', 'Spine_1', 'Center', 'Spine_2', 'Left_fhip', 'Right_fhip', 'Left_bhip',
             'Right_bhip', 'Tail_base', 'Tail_1', 'Tail_2', 'Tail_tip']
STRIDE, LOCREF_STDEV = 8.0, 7.2801


GPU_NAMES = {"CUDAExecutionProvider": "cuda", "DmlExecutionProvider": "directml"}


def _speed(sess, probe, reps=1):
    import time
    sess.run(None, probe); t = time.perf_counter()
    for _ in range(reps): sess.run(None, probe)
    return (time.perf_counter() - t) / reps


def _nvidia_driver():
    """True if the NVIDIA driver library can be loaded (without it the CUDA libraries are not even tried)"""
    import ctypes, sys
    for name in (["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]):
        try: ctypes.CDLL(name); return True
        except OSError: pass
    return False


def session(path, threads=0, probe=None, device="auto"):
    """ONNX Runtime session: on a graphics card (NVIDIA with CUDA, or any card with DirectML on Windows) when this ONNX Runtime
    supports one and, with DirectML, if probe (an input dict) is given, the card is faster than the processor on it (DirectML also
    runs on the slow software adapter of computers without a card); otherwise on the processor. device: "auto" or "cpu".
    CoreML (macOS) is not used: it cannot compile these models."""
    import onnxruntime as ort
    o = ort.SessionOptions()
    if threads: o.intra_op_num_threads = threads
    cpu = lambda: ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    gpu = [p for p in GPU_NAMES if p in ort.get_available_providers()] if device == "auto" else []
    if gpu and gpu[0] == "CUDAExecutionProvider" and not _nvidia_driver(): gpu = []
    if not gpu: return cpu()
    if hasattr(ort, "preload_dlls"):
        try: ort.preload_dlls()                   # CUDA and cuDNN libraries installed with pip (nvidia-* packages), if any
        except Exception: pass
    g = ort.SessionOptions()
    if threads: g.intra_op_num_threads = threads
    if gpu[0] == "DmlExecutionProvider": g.enable_mem_pattern = False; g.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    try:
        sg = ort.InferenceSession(path, g, providers=[gpu[0], "CPUExecutionProvider"])
        if sg.get_providers()[0] == "CPUExecutionProvider": return sg
        if probe is None or gpu[0] == "CUDAExecutionProvider": return sg   # an NVIDIA card is always faster
        sc = cpu()
        return sg if _speed(sg, probe) < _speed(sc, probe) else sc
    except Exception:
        return cpu()


def device_name(sess):
    """"cuda", "directml" or "cpu" """
    return GPU_NAMES.get(sess.get_providers()[0], "cpu")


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
