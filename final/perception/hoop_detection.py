"""Conservative detection of a complete, nearly face-on calibration hoop in a camera image.

Used by the camera calibration in the lab (`lab/lab_check.py`, the automatic scan of
hoop positions): the robot holds the hoop at known points, and this module finds its
centre in the image. The centre is accepted only when there is exactly one plausible
closed ring: the automatic scan must NEVER silently pick one of several objects.

Detection: the light, nearly circular aperture of the hoop is found as a hole contour
inside a dark region (global and local thresholding); Hough circles are the fallback.
Every candidate must show the ring's contrast profile (light inside, dark annulus,
light outside). Concentric candidates (the inner and outer rim) count as one hoop.
No robot commands or hardware access in this module.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Circle = tuple[float, float, float]  # (u, v, radius) in pixels


@dataclass(frozen=True)
class HoopDetection:
    """Result of `detect_hoop_circle`: the accepted centre (or None) and its diagnosis.

    Attributes:
        center: The hoop's centre (u, v) [px], or None when rejected.
        radius_px: Its radius [px], or None.
        method: "contour" or "hough", the stage that decided.
        reason: Human-readable diagnosis.
        candidates: All candidate circles (u, v, radius) [px] of that stage.
    """

    center: tuple[float, float] | None
    radius_px: float | None
    method: str
    reason: str
    candidates: tuple[tuple[float, float, float], ...]

    def annotate(self, image: np.ndarray) -> np.ndarray:
        """Return a BGR copy of @image with the candidates, the centre and the reason drawn."""
        preview = _to_bgr(np.asarray(image).copy())
        for u, v, r in self.candidates:
            cv2.circle(preview, (round(u), round(v)), round(r), (0, 130, 255), 2)
            cv2.circle(preview, (round(u), round(v)), 5, (0, 130, 255), -1)
        if self.center is not None:
            u, v = self.center
            cv2.drawMarker(preview, (round(u), round(v)), (0, 255, 0),
                           cv2.MARKER_CROSS, 36, 3)
        label = ('OK' if self.center is not None else 'STOP') + ': ' + self.reason
        # A dark label background makes the diagnosis legible on a white table.
        cv2.rectangle(preview, (0, 0), (min(preview.shape[1], 1100), 48), (0, 0, 0), -1)
        cv2.putText(preview, label[:100], (12, 33), cv2.FONT_HERSHEY_SIMPLEX,
                    .72, (0, 255, 0) if self.center is not None else (0, 150, 255), 2)
        return preview


def _to_bgr(preview: np.ndarray) -> np.ndarray:
    """Convert a grayscale or BGRA image to BGR; other images are returned as is."""
    if preview.ndim == 2:
        preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    if preview.ndim == 3 and preview.shape[2] == 4:
        preview = cv2.cvtColor(preview, cv2.COLOR_BGRA2BGR)
    return preview


def _to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert a 1-, 3- or 4-channel (or 2-D) camera image to grayscale."""
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 1:
        return frame[:, :, 0]
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    raise ValueError('Unsupported camera image')


def _cluster(candidates: list[Circle]) -> list[list[Circle]]:
    """Group concentric circle detections; the inner and outer rim are ONE hoop, not two.

    Args:
        candidates: Circles (u, v, radius) [px].

    Returns:
        The groups. Circles are taken largest first; each joins the first group whose
        median centre is within max(12 px, 9 % of the larger radius), else starts one.
    """
    clusters: list[list[Circle]] = []
    for u, v, radius in sorted(candidates, key=lambda item: -item[2]):
        group = next((g for g in clusters if
                      np.hypot(u - np.median([a[0] for a in g]),
                               v - np.median([a[1] for a in g])) <=
                      max(12., .09 * max(radius, max(a[2] for a in g)))), None)
        if group is None:
            clusters.append([(u, v, radius)])
        else:
            group.append((u, v, radius))
    return clusters


def _median_circle(group: list[Circle]) -> tuple[tuple[float, float], float]:
    """Median centre and median radius of one cluster of circle detections."""
    u, v = np.median([(c[0], c[1]) for c in group], axis=0)
    r = float(np.median([c[2] for c in group]))
    return (float(u), float(v)), r


def _radius_limits(h: int, w: int) -> tuple[float, float]:
    """Plausible hoop radius range [px] for an image of h x w pixels."""
    r_min = max(35., min(h, w) * .035)
    r_max = min(h, w) * .29
    return r_min, r_max


def _valid_circle(u: float, v: float, r: float, shape: tuple[int, int]) -> bool:
    """Check the radius is plausible and the circle lies fully inside the frame."""
    h, w = shape
    # Reject tiny circular hardware details and partial rings touching frame.
    r_min, r_max = _radius_limits(h, w)
    return r_min <= r <= r_max and r + 5 < u < w - r - 5 and r + 5 < v < h - r - 5


def _threshold_masks(gray: np.ndarray) -> list[np.ndarray]:
    """Binary masks of dark pixels by a global (Otsu) and a local (adaptive) threshold."""
    masks = [cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]]
    masks.append(cv2.adaptiveThreshold(gray, 255,
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY_INV, 81, 9))
    return masks


def _hole_circle(contour: np.ndarray, shape: tuple[int, int]) -> Circle | None:
    """The enclosing circle of a hole contour if it is a plausible round aperture."""
    area = cv2.contourArea(contour)
    length = cv2.arcLength(contour, True)
    if area < 1000 or length <= 0:
        return None
    circularity = 4 * np.pi * area / (length * length)
    if circularity < .76:
        return None
    (u, v), r = cv2.minEnclosingCircle(contour)
    if not _valid_circle(u, v, r, shape):
        return None
    x, y, ww, hh = cv2.boundingRect(contour)
    if min(ww, hh) == 0 or max(ww, hh) / min(ww, hh) > 1.30:
        return None
    if area / (np.pi * r * r) < .70:
        return None
    return (float(u), float(v), float(r))


def _contour_candidates(gray: np.ndarray) -> list[Circle]:
    """Round holes inside dark regions, found by thresholding and contour analysis."""
    h, w = gray.shape
    # Inner opening of the hoop is a closed contour even though its outer
    # perimeter joins the stem. Try global and local thresholding for lighting.
    items: list[Circle] = []
    for mask in _threshold_masks(gray):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((3, 3), np.uint8))
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE,
                                               cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for contour, hierarchy_row in zip(contours, hierarchy[0]):
            # The light aperture is a HOLE within the dark ring/stem.
            if hierarchy_row[3] < 0:
                continue
            circle = _hole_circle(contour, (h, w))
            if circle is not None:
                items.append(circle)
    return items


def _luminance(gray: np.ndarray, u: float, v: float, x: float, y: float,
               rr: float) -> float | None:
    """Gray value at distance rr from (u, v) along direction (x, y); None outside the image."""
    h, w = gray.shape
    xx = round(u + rr * x)
    yy = round(v + rr * y)
    return float(gray[yy, xx]) if 0 <= xx < w and 0 <= yy < h else None


def _ring_contrast_ok(gray: np.ndarray, u: float, v: float, r: float) -> bool:
    """Check the ring's contrast: light aperture, dark annulus, light surroundings.

    Rejects a single solid circular object (e.g. a robot joint housing). Sampled along
    48 rays; edge geometry alone (the Hough fallback) is too permissive.

    Args:
        gray: The grayscale image.
        u: Centre x [px].
        v: Centre y [px].
        r: Radius [px].

    Returns:
        True if enough rays show the profile.
    """
    contrasts = []
    for theta in np.linspace(0, 2 * np.pi, 48, endpoint=False):
        x, y = np.cos(theta), np.sin(theta)
        inner = _luminance(gray, u, v, x, y, .47 * r)
        outer = _luminance(gray, u, v, x, y, 1.23 * r)
        annulus = [_luminance(gray, u, v, x, y, frac * r)
                   for frac in (.85, .93, 1.00, 1.08, 1.14)]
        if inner is None or outer is None or any(z is None for z in annulus):
            continue
        contrasts.append(min(inner, outer) - min(annulus))
    return len(contrasts) >= 26 and np.median(contrasts) > 22 and \
        np.mean(np.asarray(contrasts) > 16) >= .65


def _hough_candidates(gray: np.ndarray) -> list[Circle]:
    """Hough circles that lie inside the frame and pass the ring-contrast test."""
    h, w = gray.shape
    r_min, r_max = _radius_limits(h, w)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.2)
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.3, minDist=60,
        param1=120, param2=65,
        minRadius=int(r_min),
        maxRadius=int(r_max),
    )
    if circles is None:
        return []
    return [(float(u), float(v), float(r)) for u, v, r in circles[0]
            if _valid_circle(float(u), float(v), float(r), (h, w))
            and _ring_contrast_ok(gray, float(u), float(v), float(r))]


def detect_hoop_circle(frame: np.ndarray) -> HoopDetection:
    """Find the hoop's centre conservatively; never guess between separate circles.

    Prioritises the nearly circular HOLE of the hoop; Hough is the fallback only.
    The result includes the candidates, for an annotated diagnostic image.

    Args:
        frame: The camera image (grayscale, BGR or BGRA).

    Returns:
        The detection; its `center` is None unless exactly one hoop was found.

    Raises:
        ValueError: An unsupported image shape.
    """
    gray = np.asarray(_to_gray(np.asarray(frame)), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    contours = [candidate for candidate in _contour_candidates(gray)
                if _ring_contrast_ok(gray, *candidate)]
    groups = _cluster(contours)
    if len(groups) == 1:
        center, r = _median_circle(groups[0])
        return HoopDetection(center, r, 'contour',
                             f'one closed circular hole, r={r:.0f}px', tuple(contours))
    if len(groups) > 1:
        return HoopDetection(None, None, 'contour',
                             f'{len(groups)} separate circular holes', tuple(contours))

    hough = _hough_candidates(gray)
    groups = _cluster(hough)
    if len(groups) == 1:
        center, r = _median_circle(groups[0])
        return HoopDetection(center, r, 'hough',
                             f'one circular candidate, r={r:.0f}px', tuple(hough))
    why = 'no closed circle' if not groups else f'{len(groups)} different Hough candidates'
    return HoopDetection(None, None, 'hough', why, tuple(hough))
