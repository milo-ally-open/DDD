import math


EPSILON = 1e-6
FEATURE_ORDER = ("eye_mean", "mouth", "eye_asymmetry")
EAR_LEFT = (362, 385, 387, 263, 373, 380)
EAR_RIGHT = (33, 160, 158, 133, 153, 144)
MOUTH_WIDTH = (78, 308)
MOUTH_PAIRS = ((13, 14), (82, 87), (312, 317))


def _distance(points, first, second):
    return math.dist(points[first], points[second])


def _ear(points, indices, epsilon):
    p1, p2, p3, p4, p5, p6 = indices
    numerator = _distance(points, p2, p6) + _distance(points, p3, p5)
    denominator = 2.0 * _distance(points, p1, p4)
    return numerator / max(denominator, epsilon)


def geometry_from_landmarks(landmarks, epsilon=EPSILON):
    """Compute mean EAR, MAR, and normalized left-right EAR asymmetry.

    ``landmarks`` is an ordered sequence of image-plane or normalized (x, y)
    points following the MediaPipe Face Landmarker index convention.
    """
    if len(landmarks) <= max(max(EAR_LEFT), max(EAR_RIGHT), *MOUTH_WIDTH):
        raise ValueError("Not enough landmarks to compute eye and mouth geometry.")

    left = _ear(landmarks, EAR_LEFT, epsilon)
    right = _ear(landmarks, EAR_RIGHT, epsilon)
    eye_mean = (left + right) / 2.0
    mouth_opening = sum(
        _distance(landmarks, upper, lower) for upper, lower in MOUTH_PAIRS
    ) / max(2.0 * _distance(landmarks, *MOUTH_WIDTH), epsilon)
    eye_asymmetry = abs(left - right) / max(eye_mean, epsilon)
    return {
        "ear_left": left,
        "ear_right": right,
        "eye_mean": eye_mean,
        "mouth": mouth_opening,
        "eye_asymmetry": eye_asymmetry,
    }
