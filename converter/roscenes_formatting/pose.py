import numpy as np

def extract_pose(class_id, box_2d, box_3d, intrinsics, img_w, img_h):
    """
    Projects the 3D bottom corners of a bounding box into 2D coordinates and 
    maps keypoint visibility according to the Y-axis rule and head-on exception.
    """
    x1, y1, x2, y2 = box_2d[:4]
    width = x2 - x1
    height = y2 - y1
    x_center = x1 + width / 2.0
    y_center = y1 + height / 2.0
    
    # Normalize bounding box metrics
    CX = round(min(max(x_center / img_w, 0.0), 1.0), 6)
    CY = round(min(max(y_center / img_h, 0.0), 1.0), 6)
    W = round(min(max(width / img_w, 0.0), 1.0), 6)
    H = round(min(max(height / img_h, 0.0), 1.0), 6)
    
    # Project bottom 4 corners (indices [5, 4, 7, 6] corresponding to FL, FR, RR, RL bottom corners of nuScenes 3D box)
    bottom_corners = box_3d[[5, 4, 7, 6], :]
    corners_2d = []
    mask = []
    
    for pt in bottom_corners:
        X, Y, Z = pt
        in_front = Z > 0.1
        if in_front:
            u = (X * intrinsics[0, 0] / Z) + intrinsics[0, 2]
            v = (Y * intrinsics[1, 1] / Z) + intrinsics[1, 2]
        else:
            u, v = 0.0, 0.0
        corners_2d.append([u, v])
        mask.append(in_front)
        
    corners_2d = np.array(corners_2d)
    visibilities = [0, 0, 0, 0]
    inside_mask = []
    
    for idx_k in range(4):
        px, py = corners_2d[idx_k]
        in_front = mask[idx_k]
        inside = in_front and (0 <= px < img_w) and (0 <= py < img_h)
        inside_mask.append(inside)
        
    # Check head-on or rear camera alignment exception
    V_heading = (bottom_corners[0] + bottom_corners[1]) / 2.0 - (bottom_corners[2] + bottom_corners[3]) / 2.0
    center_cam = np.mean(box_3d, axis=0)
    
    V_heading_xz = np.array([V_heading[0], V_heading[2]])
    V_ray_xz = np.array([center_cam[0], center_cam[2]])
    
    norm_h = np.linalg.norm(V_heading_xz)
    norm_r = np.linalg.norm(V_ray_xz)
    
    is_head_on = False
    if norm_h > 1e-6 and norm_r > 1e-6:
        V_heading_xz /= norm_h
        V_ray_xz /= norm_r
        sin_theta = np.abs(V_heading_xz[0] * V_ray_xz[1] - V_heading_xz[1] * V_ray_xz[0])
        if sin_theta < np.sin(np.radians(15.0)):
            is_head_on = True
            
    # Set visibility tags
    if is_head_on:
        depths = bottom_corners[:, 2]
        sorted_idxs = np.argsort(depths)
        closest_idxs = sorted_idxs[:2]
        furthest_idxs = sorted_idxs[2:]
        for idx_k in closest_idxs:
            if inside_mask[idx_k]:
                visibilities[idx_k] = 2
        for idx_k in furthest_idxs:
            if inside_mask[idx_k]:
                visibilities[idx_k] = 1
    else:
        y_coords = corners_2d[:, 1]
        hidden_idx = np.argmin(y_coords)
        for idx_k in range(4):
            if inside_mask[idx_k]:
                if idx_k == hidden_idx:
                    visibilities[idx_k] = 1
                else:
                    visibilities[idx_k] = 2
                    
    pose = [class_id, CX, CY, W, H]
    for idx_k in range(4):
        px = round(min(max(corners_2d[idx_k, 0] / img_w, 0.0), 1.0), 6) if visibilities[idx_k] > 0 else 0.0
        py = round(min(max(corners_2d[idx_k, 1] / img_h, 0.0), 1.0), 6) if visibilities[idx_k] > 0 else 0.0
        pose.extend([px, py, visibilities[idx_k]])
        
    return pose