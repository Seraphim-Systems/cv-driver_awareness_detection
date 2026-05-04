"""
Head pose estimation using cv2.solvePnP.

Returns pitch, yaw, and roll in degrees from the face landmarks.
A 3D model of a "generic" face is used as the reference.
"""
import cv2
import numpy as np

# Generic 3D face model points (cm, centred at nose tip).
# Correspond to FACE_POSE_LANDMARKS: [1, 33, 61, 199, 263, 291]
# (nose tip, right eye corner, right mouth corner, chin, left eye corner, left mouth corner)
MODEL_3D_POINTS = np.array([
    [0.0,      0.0,      0.0],      # Nose tip          (idx 1)
    [-30.0,   -30.0,   -30.0],      # Right eye corner  (idx 33)
    [-25.0,    17.0,   -25.0],      # Right mouth corner(idx 61)
    [0.0,      75.0,   -20.0],      # Chin              (idx 199)
    [30.0,    -30.0,   -30.0],      # Left eye corner   (idx 263)
    [25.0,     17.0,   -25.0],      # Left mouth corner (idx 291)
], dtype=np.float64)


def estimate_pose(pose_pts_px: np.ndarray, frame_w: int, frame_h: int
                  ) -> tuple[float, float, float] | None:
    """
    Estimate head pose from 6 pixel landmark points.

    Parameters
    ----------
    pose_pts_px : np.ndarray, shape (6, 2)
    frame_w, frame_h : frame dimensions

    Returns
    -------
    (pitch, yaw, roll) in degrees, or None on failure.
    """
    focal_length = frame_w
    centre = (frame_w / 2.0, frame_h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0,            centre[0]],
        [0,            focal_length, centre[1]],
        [0,            0,            1        ],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    image_pts = pose_pts_px.astype(np.float64)

    ok, rvec, _ = cv2.solvePnP(
        MODEL_3D_POINTS, image_pts, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    rot_mat, _ = cv2.Rodrigues(rvec)
    # Decompose rotation matrix to Euler angles
    sy = np.sqrt(rot_mat[0, 0] ** 2 + rot_mat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        # ZYX decomposition in OpenCV camera frame (X=right, Y=down, Z=depth):
        # arctan2(-r20, sy)  → Y-rotation = head turning left/right  (yaw)
        # arctan2(r21, r22)  → X-rotation = head nodding forward/back (pitch / head drop)
        # arctan2(r10, r00)  → Z-rotation = head tilting sideways     (roll)
        yaw   = np.degrees(np.arctan2(-rot_mat[2, 0], sy))
        pitch = np.degrees(np.arctan2(rot_mat[2, 1], rot_mat[2, 2]))
        roll  = np.degrees(np.arctan2(rot_mat[1, 0], rot_mat[0, 0]))
    else:
        yaw   = np.degrees(np.arctan2(-rot_mat[2, 0], sy))
        pitch = 0.0
        roll  = np.degrees(np.arctan2(-rot_mat[0, 1], rot_mat[1, 1]))

    return float(pitch), float(yaw), float(roll)
