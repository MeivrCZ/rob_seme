"""The physical camera model of perception.homography (square pixels, no skew, the
principal point at the image centre, radial k1) against a synthetic camera."""
import cv2
import numpy as np

from perception.homography import Homography

SIZE = (1920, 1200)


def synthetic_samples(k1: float, noise_px: float = 0.0, seed: int = 0):
    """A camera 1.26 m above the table looking down (as at the station) and the ring's
    centre over the whole image at three heights."""
    rng = np.random.default_rng(seed)
    f = 4900.0
    K = np.array([[f, 0, (SIZE[0] - 1) / 2], [0, f, (SIZE[1] - 1) / 2], [0, 0, 1]])
    dist = np.array([k1, 0, 0, 0, 0], float)
    R = cv2.Rodrigues(np.array([np.pi, 0.0, np.pi / 2]))[0] @ cv2.Rodrigues(
        np.array([0.02, -0.03, 0.01]))[0]
    centre = np.array([0.48, -0.05, 1.26])
    t = -R @ centre
    rvec = cv2.Rodrigues(R)[0]
    pts = []
    for z in (0.075, 0.13, 0.19):
        for u in np.linspace(150, SIZE[0] - 150, 5):
            for v in np.linspace(150, SIZE[1] - 150, 4):
                n = cv2.undistortPoints(np.array([[[u, v]]], float), K, dist).reshape(2)
                ray = R.T @ np.array([n[0], n[1], 1.0])
                s = (z - centre[2]) / ray[2]
                pts.append(centre + s * ray)
    pts = np.array(pts)
    uv = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec, t, K, dist)[0].reshape(-1, 2)
    return pts, uv + rng.normal(0, noise_px, uv.shape)


def calibration(pts, uv) -> Homography:
    hom = Homography(table_z_m=0.0, image_size=SIZE)
    hom.set_points(pts)
    for i, (x, u) in enumerate(zip(pts, uv)):
        hom.record(i, tuple(u), tuple(x))
    return hom


def test_camera_model_recovers_a_distorted_camera():
    pts, uv = synthetic_samples(k1=-0.3, noise_px=0.5)
    hom = calibration(pts, uv)
    hom.calculate(model="camera")
    assert hom.camera is not None and hom.camera["radial"]
    assert abs(hom.camera["dist"][0] + 0.3) < 0.05
    assert hom.validate()["xy_rmse_mm"] < 1.0  # 0.5 px noise; the DLT: about 1.5
    for u, v in ((960, 600), (160, 140), (1780, 1080)):  # the centre and near two corners
        x, y = hom.pixel_to_robot(u, v, 0.07)
        assert np.allclose(hom.robot_to_pixel(x, y, 0.07), (u, v), atol=1e-3)


def test_auto_prefers_the_camera_when_the_lens_distorts():
    pts, uv = synthetic_samples(k1=-0.3, noise_px=0.5)
    dlt = calibration(pts, uv)
    dlt.calculate(model="dlt")
    auto = calibration(pts, uv)
    auto.calculate(model="auto")
    assert auto.fit_info["camera_model"]["chosen"]
    assert auto.validate()["xy_rmse_mm"] < dlt.validate()["xy_rmse_mm"]


def test_the_camera_model_survives_save_and_load(tmp_path):
    pts, uv = synthetic_samples(k1=-0.2)
    hom = calibration(pts, uv)
    hom.calculate(model="camera")
    hom.save(tmp_path / "c.json")
    back = Homography.load(tmp_path / "c.json")
    assert back.camera is not None
    assert np.allclose(back.pixel_to_robot(700, 500, 0.07), hom.pixel_to_robot(700, 500, 0.07))
