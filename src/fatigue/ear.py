"""
Eye Aspect Ratio (EAR).

EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

p1..p6 are the 6 eye landmarks in the standard Soukupova & Cech formulation.
"""
import numpy as np
from scipy.spatial.distance import euclidean


def compute_ear(eye_pts: np.ndarray) -> float:
    """
    Compute EAR from a (6, 2) array of pixel landmark coordinates.

    Indices: 0=p1(left corner), 1=p2(top-left), 2=p3(top-right),
             3=p4(right corner), 4=p5(bottom-right), 5=p6(bottom-left)
    """
    p1, p2, p3, p4, p5, p6 = eye_pts
    vertical_1 = euclidean(p2, p6)
    vertical_2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)
    return float(ear)


def average_ear(left_pts: np.ndarray, right_pts: np.ndarray) -> float:
    """Return the mean EAR over both eyes."""
    return (compute_ear(left_pts) + compute_ear(right_pts)) / 2.0
