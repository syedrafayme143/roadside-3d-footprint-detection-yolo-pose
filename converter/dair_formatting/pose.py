import math
import numpy as np


def clamp(n, mi, ma):
    return max(min(ma, n), mi)


def _rotation_z(yaw):
    """Rotation matrix around Z-axis (LiDAR up-axis) by yaw angle."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ])


def _box_bottom_corners_lidar(x, y, z_center, h, w, l, yaw):
    """
    Return the 4 bottom corners of a 3D box in LiDAR frame.

    DAIR-V2X label convention:
    - (x, y, z_center): object center in virtual-LiDAR frame
    - z_bottom = z_center - h/2  (z points up; bottom is below center)
    - yaw: rotation around z-axis

    Corner layout before rotation (x=forward, y=left in LiDAR):
        0: front-right  ( l/2, -w/2)
        1: front-left   ( l/2,  w/2)
        2: rear-left    (-l/2,  w/2)
        3: rear-right   (-l/2, -w/2)

    We reorder to match ZOD kpt_names: rear_left, rear_right, front_right, front_left
    → indices [2, 3, 0, 1]
    """
    z_bottom = z_center - h / 2

    # Local corners at z=0 (relative to bottom-center), before rotation
    local = np.array([
        [ l/2,  l/2, -l/2, -l/2],   # x
        [-w/2,  w/2,  w/2, -w/2],   # y  (0=fr, 1=fl, 2=rl, 3=rr)
        [   0,    0,    0,    0],    # z
    ])

    R = _rotation_z(yaw)
    rotated = R @ local  # (3, 4)

    # Translate to world/LiDAR position
    corners = rotated + np.array([[x], [y], [z_bottom]])  # (3, 4)

    # Reorder to: front_left(1), front_right(0), rear_right(3), rear_left(2) to match Mo's standard
    return corners[:, [1, 0, 3, 2]]  # (3, 4)


def _project_to_image(corners_cam, K):
    """
    Project (3, N) points in camera frame to pixel coords.
    K is a flat 9-element array (row-major 3x3).
    Returns (N, 2) array of (u, v) pixel coordinates.
    """
    K_mat = np.array(K).reshape(3, 3)
    uvw = K_mat @ corners_cam      # (3, N)
    uv = uvw[:2] / uvw[2]          # (2, N) — perspective divide
    return uv.T                    # (N, 2)


def extract_pose(pose_class, label, calib_intrinsic, calib_lidar2cam, width, height):
    """
    Convert one DAIR-V2X label entry into a YOLO-Pose annotation list.

    Args:
        pose_class:       unified class index (int)
        label:            dict from label/camera/<id>.json
        calib_intrinsic:  dict from calib/camera_intrinsic/<id>.json
        calib_lidar2cam:  dict from calib/virtuallidar_to_camera/<id>.json
        width, height:    image dimensions in pixels

    Returns:
        list of 17 floats:
        [class, cx_n, cy_n, w_n, h_n,
          kpt0_x, kpt0_y, kpt0_v,   # front_left
          kpt1_x, kpt1_y, kpt1_v,   # front_right
          kpt2_x, kpt2_y, kpt2_v,   # rear_right
          kpt3_x, kpt3_y, kpt3_v]   # rear_left
    """
    # --- 2D bounding box (already in pixel coords) ---
    box = label["2d_box"]
    xmin, ymin, xmax, ymax = box["xmin"], box["ymin"], box["xmax"], box["ymax"]
    cx_n = clamp(((xmin + xmax) / 2) / width,  0, 1)
    cy_n = clamp(((ymin + ymax) / 2) / height, 0, 1)
    bw_n = clamp((xmax - xmin) / width,         0, 1)
    bh_n = clamp((ymax - ymin) / height,        0, 1)

    # --- 3D box in LiDAR frame ---
    dims = label["3d_dimensions"]
    h = float(dims["h"])
    w = float(dims["w"])
    l = float(dims["l"])
    loc = label["3d_location"]
    x = float(loc["x"])
    y = float(loc["y"])
    z = float(loc["z"])
    yaw = float(label["rotation"])

    # 4 bottom corners in LiDAR frame (3, 4)
    corners_lidar = _box_bottom_corners_lidar(x, y, z, h, w, l, yaw)

    # --- LiDAR → camera transform ---
    R = np.array(calib_lidar2cam["rotation"]).reshape(3, 3)
    T = np.array(calib_lidar2cam["translation"]).reshape(3, 1)
    corners_cam = R @ corners_lidar + T  # (3, 4)

    # --- Project to image ---
    K = calib_intrinsic["cam_K"]
    pts_2d = _project_to_image(corners_cam, K)  # (4, 2)

    # --- Normalize and assign visibility ---
    norm_pts = [(pt[0] / width, pt[1] / height) for pt in pts_2d]

    # Visibility=1 for the keypoint with the highest image y (most "grounded")
    max_idx = max(range(4), key=lambda i: norm_pts[i][1])

    result = [pose_class, cx_n, cy_n, bw_n, bh_n]
    for i, (px, py) in enumerate(norm_pts):
        if px < 0 or px > 1 or py < 0 or py > 1:
            px, py, v = clamp(px, 0, 1), clamp(py, 0, 1), 0
        elif i == max_idx:
            v = 1
        else:
            v = 2
        result.extend([px, py, v])

    return result
