"""
Mouth Aspect Ratio (MAR) for yawn detection.

MAR = (||p2-p8|| + ||p3-p7|| + ||p4-p6||) / (2 * ||p1-p5||)

Uses 8 mouth landmarks from MediaPipe Face Mesh.
"""
import numpy as np
from scipy.spatial.distance import euclidean


def compute_mar(mouth_pts: np.ndarray) -> float:
    """
    Compute MAR from a (8, 2) array of pixel landmark coordinates.

    MOUTH_MAR landmark order (indices into the array):
      0: left corner (61)     1: right corner (291)
      2: upper-left  (39)     3: lower-left   (181)
      4: upper-centre (0)     5: lower-centre (17)
      6: upper-right (269)    7: lower-right  (405)

    Vertical pairs: (2,3), (4,5), (6,7)  —  horizontal: (0,1)
    """
    corner_l, corner_r = mouth_pts[0], mouth_pts[1]
    upper_l,  lower_l  = mouth_pts[2], mouth_pts[3]
    upper_c,  lower_c  = mouth_pts[4], mouth_pts[5]
    upper_r,  lower_r  = mouth_pts[6], mouth_pts[7]

    vert_1 = euclidean(upper_l, lower_l)
    vert_2 = euclidean(upper_c, lower_c)
    vert_3 = euclidean(upper_r, lower_r)
    horiz  = euclidean(corner_l, corner_r)
    mar = (vert_1 + vert_2 + vert_3) / (2.0 * horiz + 1e-6)
    return float(mar)
