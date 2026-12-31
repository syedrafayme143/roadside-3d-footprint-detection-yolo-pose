import numpy as np

def get_class_id(obj_type, length):
    if obj_type in ["Car", "Van"]:
        if length < 6.0:
            return 0  # car
        else:
            return 3  # trucks
    elif obj_type == "Pedestrian":
        return 1  # pedestrian
    elif obj_type in ["Cyclist", "Motorcyclist", "Tricyclist"]:
        return 2  # bike
    elif obj_type == "Truck":
        return 3  # trucks
    elif obj_type == "Bus":
        return 4  # buses
    return None

def get_rotation_matrix_z(yaw):
    cos_y = np.cos(yaw)
    sin_y = np.sin(yaw)
    return np.array([
        [cos_y, -sin_y, 0],
        [sin_y,  cos_y, 0],
        [0,      0,     1]
    ])

def compute_3d_box_corners(center, dim, yaw):
    R = get_rotation_matrix_z(yaw)
    l, w, h = dim
    
    # 3D bounding box corners in object coordinates (centered at origin)
    x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
    y_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
    z_corners = [h/2, h/2, h/2, h/2, -h/2, -h/2, -h/2, -h/2]
    
    corners = np.vstack([x_corners, y_corners, z_corners])
    corners_3d = np.dot(R, corners).T + np.array(center)
    return corners_3d

def project_to_image(points_3d, intrinsic, extrinsic):
    N = points_3d.shape[0]
    points_3d_hom = np.hstack([points_3d, np.ones((N, 1))])
    
    # Project to camera coordinates
    points_cam = np.dot(extrinsic, points_3d_hom.T).T
    
    # Project to image plane
    points_2d_hom = np.dot(intrinsic, points_cam[:, :3].T).T
    
    z = points_2d_hom[:, 2]
    x = points_2d_hom[:, 0] / z
    y = points_2d_hom[:, 1] / z
    
    mask = z > 0
    return np.vstack([x, y]).T, mask