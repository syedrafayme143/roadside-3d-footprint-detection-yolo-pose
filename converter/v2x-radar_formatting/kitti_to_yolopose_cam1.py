"""
KITTI txt → YOLO Pose Conversion (camera1 only)
=================================================

Uses camera1 (reference camera) only.
Output is a fully self-contained YOLO pose label in image space —
no calib file needed at training or visualisation time.

Input files required per frame:
  - labels/000000.txt         : KITTI label file
  - calib/000000.calib        : Calibration file (used during conversion only)

Output per frame:
  - output/000000.txt

YOLO Pose label format (one object per line):
  class cx cy w h  px0 py0 vis0  px1 py1 vis1  ...  px7 py7 vis7

Where ALL values are normalized [0,1] in image space:
  - class         : integer class id
  - cx cy         : 2D box center
  - w h           : 2D box width and height
  - px py (×N)    : projected 3D box corner, normalized [0,1]
                    set to 0.0 when corner is not visible (vis=0)
  - vis (×N)      : per-keypoint visibility (0=not visible, 1=occluded, 2=fully visible)

=============================================================================
CORRECTIONS APPLIED (KITTI → YOLO Pose)
=============================================================================

1. VISIBILITY FILTER
   Skip objects where 2D box == "0 0 200 200" (off-screen sentinel).
   Also skip degenerate clipped boxes (x1=0, y1=0, x2=img_w-1, y2=img_h-1).

2. 2D BOX — pixel coords → YOLO normalized [0,1]
   KITTI stores x1,y1,x2,y2 in pixels.
   YOLO expects cx,cy,w,h normalized by image width/height.
     cx = ((x1+x2)/2) / img_w
     cy = ((y1+y2)/2) / img_h
     w  = (x2-x1) / img_w
     h  = (y2-y1) / img_h
   NOTE: KITTI 2D boxes may be clipped to image boundaries for partially
   visible objects. This is expected and kept as-is.

3. LOCATION — bottom-center → centroid
   KITTI y_cam is at the bottom face of the object (ground level).
     y_cam_centroid = y_cam_bottom - h/2

4. FRAME — camera1 → lidar/ego
   Apply inverse of Tr_velo_to_cam extrinsic:
     centroid_lidar = R_inv @ centroid_cam + t_inv

5. DIMENSIONS — no change needed
   KITTI h,w,l are already full sizes in metres.

6. YAW — camera ry → lidar yaw
   KITTI ry: rotation around camera y-axis, from +z_cam.
     heading_cam   = [sin(ry), 0, cos(ry)]
     heading_lidar = R_inv @ heading_cam
     yaw_lidar     = atan2(heading_lidar.y, heading_lidar.x) - pi/2
   The -pi/2 corrects the systematic +90 deg offset between KITTI and
   CARLA/lidar yaw conventions.

7. 8 CORNERS — computed in lidar frame
   Derived from centroid + dimensions + yaw, then rotated and translated.
   Corner ordering:
     0: front-left-bottom   1: front-right-bottom
     2: rear-right-bottom   3: rear-left-bottom
     4: front-left-top      5: front-right-top
     6: rear-right-top      7: rear-left-top

8. CORNERS PROJECTED TO IMAGE — lidar frame → image pixels → normalized
   Using Tr_velo_to_cam (extrinsic) and P2 (intrinsic) from calib:
     pts_cam = Tr_velo_to_cam @ pts_lidar_homogeneous
     pts_img = K @ pts_cam
     u = pts_img.x / pts_img.z / img_w    # normalized [0,1]
     v = pts_img.y / pts_img.z / img_h    # normalized [0,1]
   IMPORTANT: corners with vis=0 (not visible) are set to 0.0, NOT -1.
   YOLO pose requires all coordinate values >= 0. Visibility flag alone
   signals that the keypoint should be ignored during training.

9. PER-KEYPOINT VISIBILITY — derived from KITTI fields + projection
   KITTI has no per-keypoint visibility, but it is derived as follows:
     0 = not visible: corner behind camera (z_cam <= 0) OR projects outside
         image bounds [0,1] → coordinates set to 0.0
     1 = occluded:    corner projects inside image BUT object is occluded
                      (KITTI occluded field > 0)
     2 = fully visible: corner projects inside image AND object not occluded
                      (KITTI occluded == 0)
   KITTI occluded field values:
     0 = fully visible
     1 = partly occluded
     2 = largely occluded
     3 = unknown
=============================================================================
"""

import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration — adjusted to v2x-radar-infrastructure dataset
# ---------------------------------------------------------------------------

CLASS_MAP = {
    "Car":        0,
    "Truck":      1,
    "Bus":        2,
    "Pedestrian": 3,
    "Pedestrain": 3,  # handle common misspelling in some dataset frames
    "Cyclist":    4,
}

IMAGE_WIDTH  = 1536   # camera1 image width
IMAGE_HEIGHT = 864    # camera1 image height


# ---------------------------------------------------------------------------
# Calibration parsing
# ---------------------------------------------------------------------------

def parse_calib(calib_path: str) -> dict:
    """Parse .calib file, return camera1 extrinsic and intrinsic."""
    calib = {}
    with open(calib_path) as f:
        for line in f:
            line = line.strip()
            if not line or ':' not in line:
                continue
            key, vals = line.split(':', 1)
            calib[key.strip()] = np.array(list(map(float, vals.split())))

    def to_4x4(arr):
        return np.vstack([arr.reshape(3, 4), [0, 0, 0, 1]])

    Tr = to_4x4(calib["Tr_velo_to_cam"])   # lidar → camera1
    K  = calib["P2"].reshape(3, 4)[:, :3]  # camera1 intrinsic 3x3
    R  = Tr[:3, :3]
    t  = Tr[:3, 3]

    return {
        "Tr":    Tr,
        "K":     K,
        "R_inv": R.T,
        "t_inv": -R.T @ t,
    }


# ---------------------------------------------------------------------------
# KITTI label parsing
# ---------------------------------------------------------------------------

def parse_kitti_labels(label_path: str, img_w: int, img_h: int) -> list:
    """
    Parse KITTI label .txt file.
    Returns only objects visible in camera1 (2D box != 0 0 200 200).
    """
    objects = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue

            obj_type = parts[0]
            if obj_type not in CLASS_MAP:
                continue

            x1, y1, x2, y2 = map(float, parts[4:8])

            # Correction 1: skip off-screen objects (sentinel: 0 0 200 200)
            if x1 == 0 and y1 == 0 and x2 == 200 and y2 == 200:
                continue

            # Skip degenerate fully-clipped boxes spanning the whole image
            if x1 == 0 and y1 == 0 and x2 == img_w - 1 and y2 == img_h - 1:
                continue

            objects.append({
                "type":     obj_type,
                "occluded": int(parts[2]),   # 0=fully visible, 1=partly,
                                             # 2=largely, 3=unknown
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "h":     float(parts[8]),
                "w":     float(parts[9]),
                "l":     float(parts[10]),
                "x_cam": float(parts[11]),
                "y_cam": float(parts[12]),
                "z_cam": float(parts[13]),
                "ry":    float(parts[14]),
            })
    return objects


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def to_lidar_centroid(x_cam, y_cam, z_cam, h, R_inv, t_inv):
    """Corrections 3+4: camera bottom-center → lidar centroid."""
    centroid_cam = np.array([x_cam, y_cam - h / 2, z_cam])
    return R_inv @ centroid_cam + t_inv


def to_lidar_yaw(ry, R_inv):
    """Correction 6: camera ry → lidar yaw (radians).
    A -90 degree offset is applied to correct the systematic convention
    difference between KITTI (yaw from +z_cam) and CARLA/lidar (yaw from +x_lidar).
    """
    heading_cam   = np.array([np.sin(ry), 0.0, np.cos(ry)])
    heading_lidar = R_inv @ heading_cam
    yaw = np.arctan2(heading_lidar[1], heading_lidar[0])
    return yaw - np.pi / 2  # correct +90 deg offset


def get_8_corners_lidar(cx, cy, cz, l, w, h, yaw):
    """Correction 7: compute 8 corners in lidar frame.
    Corner ordering:
      0: front-left-bottom   1: front-right-bottom
      2: rear-right-bottom   3: rear-left-bottom
      4: front-left-top      5: front-right-top
      6: rear-right-top      7: rear-left-top
    """
    dx, dy, dz = l / 2, w / 2, h / 2
    corners_obj = np.array([
        [ dx,  dy, -dz],   # 0: front-left-bottom
        [ dx, -dy, -dz],   # 1: front-right-bottom
        [-dx, -dy, -dz],   # 2: rear-right-bottom
        [-dx,  dy, -dz],   # 3: rear-left-bottom
        [ dx,  dy,  dz],   # 4: front-left-top
        [ dx, -dy,  dz],   # 5: front-right-top
        [-dx, -dy,  dz],   # 6: rear-right-top
        [-dx,  dy,  dz],   # 7: rear-left-top
    ])
    Rz = np.array([
        [ np.cos(yaw), -np.sin(yaw), 0],
        [ np.sin(yaw),  np.cos(yaw), 0],
        [ 0,            0,           1],
    ])
    return (Rz @ corners_obj.T).T + np.array([cx, cy, cz])


def project_corners_normalized(corners_lidar, Tr, K, img_w, img_h, occluded):
    """
    Corrections 8+9: project 8 lidar-frame corners → normalized image coords
    with per-keypoint visibility.

    Visibility convention (YOLO pose standard):
      0 = not visible: behind camera OR outside image bounds → coords = 0.0
      1 = occluded:    inside image but KITTI occluded > 0
      2 = fully visible: inside image and KITTI occluded == 0

    IMPORTANT: coords for vis=0 corners are set to 0.0 (not -1),
    because YOLO pose requires all coordinate values to be >= 0.

    Returns:
      uv  : (8, 2) normalized coords, 0.0 where not visible
      vis : (8,)   integer visibility per corner (0, 1, or 2)
    """
    corners_h   = np.hstack([corners_lidar, np.ones((8, 1))])  # (8,4)
    corners_cam = (Tr @ corners_h.T).T[:, :3]                  # (8,3)
    corners_img = (K @ corners_cam.T).T                        # (8,3)

    # Default: coords=0.0, vis=0 (not visible) — YOLO-safe defaults
    uv  = np.zeros((8, 2), dtype=float)
    vis = np.zeros(8, dtype=int)

    in_front = corners_cam[:, 2] > 0
    if np.any(in_front):
        u = corners_img[in_front, 0] / corners_img[in_front, 2] / img_w
        v = corners_img[in_front, 1] / corners_img[in_front, 2] / img_h

        in_image = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)

        idx = np.where(in_front)[0]
        for i, (ui, vi, inside) in enumerate(zip(u, v, in_image)):
            corner_idx = idx[i]
            if inside:
                uv[corner_idx]  = [ui, vi]
                # Correction 9: map KITTI occluded → YOLO visibility
                vis[corner_idx] = 1 if occluded > 0 else 2
            # else: corner in front of camera but outside image bounds
            # → coords stay 0.0, vis stays 0

    return uv, vis


def bbox2d_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """Correction 2: KITTI pixel bbox → YOLO normalized cx,cy,w,h."""
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return cx, cy, w, h


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert_frame(label_path: str, calib_path: str, output_dir: str,
                  frame_name: str = None,
                  img_w: int = IMAGE_WIDTH, img_h: int = IMAGE_HEIGHT,
                  num_keypoints: int = 8):
    """Convert one frame from KITTI format to YOLO Pose (camera1 only)."""
    if frame_name is None:
        frame_name = Path(label_path).stem

    calib   = parse_calib(calib_path)
    objects = parse_kitti_labels(label_path, img_w, img_h)

    Tr    = calib["Tr"]
    K     = calib["K"]
    R_inv = calib["R_inv"]
    t_inv = calib["t_inv"]

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / f"v2xradar_{frame_name}.txt"

    lines = []
    for obj in objects:
        cls = CLASS_MAP[obj["type"]]

        # Correction 2: 2D box → normalized
        cx, cy, w, h = bbox2d_to_yolo(
            obj["x1"], obj["y1"], obj["x2"], obj["y2"], img_w, img_h
        )

        # Corrections 3+4: location camera → lidar centroid
        centroid = to_lidar_centroid(
            obj["x_cam"], obj["y_cam"], obj["z_cam"], obj["h"], R_inv, t_inv
        )

        # Correction 6: yaw
        yaw = to_lidar_yaw(obj["ry"], R_inv)

        # Correction 7: 8 corners in lidar frame
        corners_lidar = get_8_corners_lidar(
            *centroid, obj["l"], obj["w"], obj["h"], yaw
        )

        # Corrections 8+9: project corners + per-keypoint visibility
        corners_uv, vis = project_corners_normalized(
            corners_lidar, Tr, K, img_w, img_h, obj["occluded"]
        )

        # Select subset of keypoints
        corners_uv = corners_uv[:num_keypoints]
        vis        = vis[:num_keypoints]

        # Interleave: px0 py0 vis0  px1 py1 vis1 ...
        kpts = " ".join(
            f"{corners_uv[i,0]:.6f} {corners_uv[i,1]:.6f} {vis[i]}"
            for i in range(num_keypoints)
        )

        # Final YOLO Pose line:
        # class cx cy w h  px0 py0 vis0  px1 py1 vis1 ... pxN pyN visN
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {kpts}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))

    kpts_label = f"{num_keypoints} keypoint{'s' if num_keypoints != 1 else ''}"
    print(f"Frame {frame_name}: {len(lines)} visible objects ({kpts_label}) → {out_path}")


def convert_dataset(labels_dir: str, calib_dir: str, output_dir: str,
                    img_w: int = IMAGE_WIDTH, img_h: int = IMAGE_HEIGHT,
                    num_keypoints: int = 8):
    """Convert all frames in a dataset split."""
    label_files = sorted(Path(labels_dir).glob("*.txt"))
    print(f"Found {len(label_files)} frames in {labels_dir}\n")
    for label_path in label_files:
        frame      = label_path.stem
        calib_path = Path(calib_dir) / f"{frame}.calib"
        if not calib_path.exists():
            calib_path = Path(calib_dir) / f"{frame}.txt"
        if not calib_path.exists():
            print(f"WARNING: no calib for {frame}, skipping")
            continue
        convert_frame(str(label_path), str(calib_path),
                      output_dir, frame, img_w, img_h, num_keypoints)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert KITTI labels to YOLO Pose format (camera1, image space)"
    )
    parser.add_argument("--labels",  required=True,
                        help="KITTI label directory or single .txt file")
    parser.add_argument("--calib",   required=True,
                        help="Calib directory or single .calib file")
    parser.add_argument("--output",  required=True,
                        help="Output directory")
    parser.add_argument("--img_w",   type=int, default=IMAGE_WIDTH)
    parser.add_argument("--img_h",   type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--keypoints", type=int, default=8, choices=[4, 8],
                        help="Number of keypoints: 4 (bottom face only) or 8 (all corners)")
    args = parser.parse_args()

    lp = Path(args.labels)
    cp = Path(args.calib)

    if lp.is_file():
        convert_frame(str(lp), str(cp), args.output,
                      img_w=args.img_w, img_h=args.img_h,
                      num_keypoints=args.keypoints)
    else:
        convert_dataset(str(lp), str(cp), args.output,
                        img_w=args.img_w, img_h=args.img_h,
                        num_keypoints=args.keypoints)