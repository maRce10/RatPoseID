"""Pose features of the research pipeline (rat_behavior_classification, round 10): the window features of the CIN-2 v06 pipeline
(Laura Montes, behavior_pipeline_v06.qmd, copied below unchanged) plus context, silhouette and image-network features."""
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
WINDOW_SIZE, STEP_SIZE, FPS = 45, 5, 30

def compute_velocity(coords):
    return np.diff(coords, axis=0)

def compute_speed(velocity):
    return np.linalg.norm(velocity, axis=2)

def compute_distance_matrix(points):
    n = points.shape[1]
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(points[:, i] - points[:, j], axis=1)
            dists.append(d)
    return np.stack(dists, axis=1)

def compute_body_elongation(coords, head_idx, tail_idx):
    """Distancia vertical (eje Y) entre cabeza y cola."""
    return np.abs(coords[:, head_idx, 1] - coords[:, tail_idx, 1])

def compute_body_angle(coords, head_idx, tail_idx):
    """Ángulo del eje corporal respecto a la horizontal, en radianes"""
    dx = coords[:, head_idx, 0] - coords[:, tail_idx, 0]
    dy = coords[:, head_idx, 1] - coords[:, tail_idx, 1]
    return np.arctan2(dy, dx)
def compute_angle_between_points(coords, idx_a, idx_b):
    """
    Ángulo entre dos puntos corporales respecto a la horizontal.
    Se calcula frame por frame.
    """
    dx = coords[:, idx_a, 0] - coords[:, idx_b, 0]
    dy = coords[:, idx_a, 1] - coords[:, idx_b, 1]
    return np.arctan2(dy, dx)

def compute_relative_velocity_to_centroid(coords, point_idx):
    """
    Velocidad de un punto corporal relativa al centroide de la rata.
    El centroide se calcula como el promedio de todos los keypoints por frame.
    """
    centroid = coords.mean(axis=1)  # (frames, 2)
    relative_pos = coords[:, point_idx] - centroid
    rel_vel = np.diff(relative_pos, axis=0)
    return np.linalg.norm(rel_vel, axis=1)


def compute_head_rotation(coords, left_ear_idx, right_ear_idx):
    """Velocidad de rotación del eje entre orejas """
    dx = coords[:, left_ear_idx, 0] - coords[:, right_ear_idx, 0]
    dy = coords[:, left_ear_idx, 1] - coords[:, right_ear_idx, 1]
    angle = np.arctan2(dy, dx)
    return np.abs(np.diff(np.unwrap(angle)))  # velocidad angular (unwrap evita saltos en ±pi)

def egocentric_transform(coords_centered, body_angle, scale):
   
    cos_t = np.cos(-body_angle)
    sin_t = np.sin(-body_angle)

    x = coords_centered[..., 0]
    y = coords_centered[..., 1]

    x_rot = x * cos_t[:, None] - y * sin_t[:, None]
    y_rot = x * sin_t[:, None] + y * cos_t[:, None]

    coords_rot = np.stack([x_rot, y_rot], axis=-1)
    coords_ego = coords_rot / scale[:, None, None]

    return coords_ego

def extract_features(df):

    columns_xy = [
        c for c in df.columns
        if c.endswith("_x") or c.endswith("_y")
    ]

    data = df[columns_xy].values

    if data.shape[1] % 2 != 0:
        data = data[:, :-1]

    num_keypoints = data.shape[1] // 2

    KNOWN_KEYPOINTS = [
        'Nose', 'Left_ear', 'Right_ear', 'Spine_1', 'Center', 'Spine_2',
        'Left_fhip', 'Right_fhip', 'Left_bhip', 'Right_bhip',
        'Tail_base', 'Tail_1', 'Tail_2', 'Tail_tip'
    ]

    def match_keypoint(col_name, known_list):
        base = col_name[:-2]  # quita "_x" o "_y"

        for kp in sorted(known_list, key=len, reverse=True):
            if base.endswith(kp):
                return kp
        return None

    keypoint_names = []
    for c in columns_xy:
        kp = match_keypoint(c, KNOWN_KEYPOINTS)
        if kp is not None and kp not in keypoint_names:
            keypoint_names.append(kp)

    coords_raw = data.reshape(len(df), num_keypoints, 2)

    HEAD_IDX = keypoint_names.index("Nose")
    TAIL_IDX = keypoint_names.index("Tail_base")
    LEFT_EAR_IDX = keypoint_names.index("Left_ear")
    RIGHT_EAR_IDX = keypoint_names.index("Right_ear")
    SPINE_1_IDX = keypoint_names.index("Spine_1")
    SPINE_2_IDX = keypoint_names.index("Spine_2")

    LEFT_FHIP_IDX = keypoint_names.index("Left_fhip")
    RIGHT_FHIP_IDX = keypoint_names.index("Right_fhip")
    LEFT_BHIP_IDX = keypoint_names.index("Left_bhip")
    RIGHT_BHIP_IDX = keypoint_names.index("Right_bhip")

    centroid_raw = coords_raw.mean(axis=1)                     
    coords_centered = coords_raw - centroid_raw[:, None, :]    

    body_angle = compute_body_angle(coords_raw, HEAD_IDX, TAIL_IDX)  # (N,)
    scale = np.linalg.norm(coords_raw[:, HEAD_IDX] - coords_raw[:, TAIL_IDX], axis=1)
    scale = np.where(scale < 1e-3, np.nan, scale)
    scale = pd.Series(scale).interpolate().bfill().ffill().values
    scale = np.where(np.isnan(scale) | (scale < 1e-3), 1e-3, scale)

    coords_ego = egocentric_transform(coords_centered, body_angle, scale)

    vel = compute_velocity(coords_ego)
    speed = compute_speed(vel)
    dist = compute_distance_matrix(coords_ego)   
    acc = np.diff(vel, axis=0)

    centroid_vel = np.diff(centroid_raw, axis=0)            
    centroid_speed_raw = np.linalg.norm(centroid_vel, axis=1)   

    min_len = min(len(coords_ego), len(vel), len(acc), len(speed), len(dist),
                   len(centroid_speed_raw))

    pos = coords_ego[:min_len]
    vel = vel[:min_len]
    acc = acc[:min_len]
    speed = speed[:min_len]
    dist = dist[:min_len]
    scale_trim = scale[:min_len]

    centroid_speed_raw = centroid_speed_raw[:min_len]
    centroid_speed = centroid_speed_raw / scale_trim    
    centroid_pos = centroid_raw[:min_len]               

    pos_flat = pos.reshape(min_len, -1)
    vel_flat = vel.reshape(min_len, -1)
    acc_flat = acc.reshape(min_len, -1)


    elongation_raw = compute_body_elongation(coords_raw, HEAD_IDX, TAIL_IDX)[:min_len]
    elongation = elongation_raw / scale_trim   # normalizada (~seno del ángulo de inclinación)


    body_angle_trim = body_angle[:min_len + 1]
    body_angular_vel = np.diff(np.unwrap(body_angle_trim))[:min_len]

    rel_speed_raw = compute_relative_velocity_to_centroid(coords_raw, HEAD_IDX)[:min_len]
    rel_speed = rel_speed_raw / scale_trim

    head_rotation = compute_head_rotation(coords_ego, LEFT_EAR_IDX, RIGHT_EAR_IDX)[:min_len]


    left_front_angle = compute_angle_between_points(
        coords_ego, LEFT_FHIP_IDX, SPINE_1_IDX
    )[:min_len]

    right_front_angle = compute_angle_between_points(
        coords_ego, RIGHT_FHIP_IDX, SPINE_1_IDX
    )[:min_len]

    left_back_angle = compute_angle_between_points(
        coords_ego, LEFT_BHIP_IDX, SPINE_2_IDX
    )[:min_len]

    right_back_angle = compute_angle_between_points(
        coords_ego, RIGHT_BHIP_IDX, SPINE_2_IDX
    )[:min_len]

    dist_norm = dist  # coords_ego ya está dividido por scale: no normalizar dos veces
    overall_speed = speed.mean(axis=1)  

    features_out = np.concatenate([
        pos_flat,
        vel_flat,
        acc_flat,
        speed,
        dist_norm,
        elongation.reshape(-1, 1),
        body_angular_vel.reshape(-1, 1),
        rel_speed.reshape(-1, 1),
        head_rotation.reshape(-1, 1),
        centroid_speed.reshape(-1, 1),   

        # ángulos como sin/cos (sin discontinuidad en ±pi)
        np.sin(left_front_angle).reshape(-1, 1),
        np.cos(left_front_angle).reshape(-1, 1),
        np.sin(right_front_angle).reshape(-1, 1),
        np.cos(right_front_angle).reshape(-1, 1),
        np.sin(left_back_angle).reshape(-1, 1),
        np.cos(left_back_angle).reshape(-1, 1),
        np.sin(right_back_angle).reshape(-1, 1),
        np.cos(right_back_angle).reshape(-1, 1),
    ], axis=1)

    extra_signals = {
        "overall_speed": overall_speed,
        "centroid_speed": centroid_speed,
        "centroid_pos": centroid_pos,
        "elongation": elongation,
        "body_angular_vel": body_angular_vel,
        "rel_speed": rel_speed,
        "scale": scale_trim,
    }

    return features_out, extra_signals

def compute_window_stats(window_signals):

    eps = 1e-6

    overall_speed_w = window_signals["overall_speed"]
    centroid_speed_w = window_signals["centroid_speed"]
    centroid_pos_w = window_signals["centroid_pos"]
    elongation_w = window_signals["elongation"]
    body_angular_vel_w = window_signals["body_angular_vel"]
    rel_speed_w = window_signals["rel_speed"]
    scale_w = window_signals["scale"]

    path_length = np.sum(centroid_speed_w)
    mean_scale = np.mean(scale_w) if len(scale_w) > 0 else 1.0
    net_displacement = np.linalg.norm(centroid_pos_w[-1] - centroid_pos_w[0]) / (mean_scale + eps)
    straightness = net_displacement / (path_length + eps)

    if len(rel_speed_w) >= 4:
        centered = rel_speed_w - rel_speed_w.mean()
        fft_vals = np.abs(np.fft.rfft(centered))
        total_power = fft_vals.sum() + eps
        periodicity_ratio = fft_vals.max() / total_power
    else:
        periodicity_ratio = 0.0

    return np.array([
        np.mean(overall_speed_w), np.std(overall_speed_w),
        np.min(overall_speed_w), np.max(overall_speed_w),

        np.mean(centroid_speed_w), np.std(centroid_speed_w),
        path_length, net_displacement, straightness,

        np.std(elongation_w),
        np.std(body_angular_vel_w),

        periodicity_ratio,
    ])

def create_windows(features, extra_signals):
    windows = []
    stats = []

    n = len(features)

    for i in range(0, n - WINDOW_SIZE, STEP_SIZE):

        window = features[i:i + WINDOW_SIZE]
        windows.append(window)

        window_signals = {
            key: value[i:i + WINDOW_SIZE]
            for key, value in extra_signals.items()
        }
        stats.append(compute_window_stats(window_signals))

    return np.array(windows), np.array(stats)



