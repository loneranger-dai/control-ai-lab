"""Estimate a red sphere from calibrated MuJoCo RGB-D, without scene-state observations."""
from dataclasses import dataclass
from math import isfinite

import mujoco
import numpy as np

from .scene import DEPTH_CAMERA


def project_masked_points(rgb, depth, rotation, camera_position, fovy, noise_std=0., rng=None):
    """Back-project selected RGB pixels with axial depth and MuJoCo camera axes."""
    image = rgb.astype(np.float32)
    red, green, blue = np.moveaxis(image, -1, 0)
    mask = (red > 64) & (red > 1.65 * green) & (red > 1.45 * blue)
    mask &= np.isfinite(depth) & (depth > 0)
    rows, cols = np.nonzero(mask)
    distances = depth[rows, cols].astype(float)
    if noise_std and len(distances):
        distances += rng.normal(0., noise_std, len(distances))
    height, width = depth.shape
    focal = height / (2 * np.tan(np.deg2rad(float(fovy)) / 2))
    camera_points = np.column_stack(((cols + .5 - width / 2) * distances / focal,
                                    (height / 2 - rows - .5) * distances / focal, -distances))
    return camera_points @ rotation.T + camera_position


def sphere_center(points, camera_position, radius):
    """Correct the point-cloud centroid for the visible spherical cap."""
    if len(points) < 9:
        return None
    centroid = np.mean(points, axis=0)
    ray = centroid - camera_position
    length = np.linalg.norm(ray)
    if length <= 1e-12:
        return None
    center = centroid + (2 * radius / 3) * ray / length
    # Fixed-radius robust Gauss-Newton fit on the measured front surface.
    for _ in range(5):
        vectors = center - points
        lengths = np.linalg.norm(vectors, axis=1)
        residual = lengths - radius
        jac = vectors / np.maximum(lengths[:, None], 1e-9)
        weight = np.minimum(1., .0045 / np.maximum(np.abs(residual), 1e-9))
        gradient = jac.T @ (weight * residual)
        step = np.linalg.solve(jac.T @ (weight[:, None] * jac) + .025 * np.eye(3), gradient)
        size = np.linalg.norm(step)
        center -= step * min(1., .012 / max(size, 1e-12))
    if np.median(np.abs(np.linalg.norm(points - center, axis=1) - radius)) > .009:
        return None
    # A large displacement can indicate an incomplete or contaminated silhouette.
    return center if np.linalg.norm(center - centroid) < 1.1 * radius else None


@dataclass(frozen=True)
class Estimate:
    position: np.ndarray
    velocity: np.ndarray
    age_s: float


class SphereTracker:
    def __init__(self, measurement_std=.003, acceleration_std=.65):
        self.measurement_std = measurement_std
        self.acceleration_std = acceleration_std
        self.reset()

    def reset(self):
        self.state = None
        self.covariance = None
        self.time = None
        self.last_seen = None

    def update(self, time_s, measurement):
        if self.state is None:
            if measurement is None:
                return None
            self.state = np.r_[measurement, np.zeros(3)]
            self.covariance = np.diag([self.measurement_std**2] * 3 + [.20**2] * 3)
            self.last_seen = time_s
        else:
            dt = max(0., time_s - self.time)
            transition = np.eye(6)
            transition[:3, 3:] = dt * np.eye(3)
            drive = np.vstack((.5 * dt**2 * np.eye(3), dt * np.eye(3)))
            self.state = transition @ self.state
            self.covariance = transition @ self.covariance @ transition.T + self.acceleration_std**2 * drive @ drive.T
            if measurement is not None:
                noise = self.measurement_std**2 * np.eye(3)
                innovation = measurement - self.state[:3]
                innovation_cov = self.covariance[:3, :3] + noise
                if innovation @ np.linalg.solve(innovation_cov, innovation) <= 30:
                    gain = np.linalg.solve(innovation_cov, self.covariance[:3]).T
                    self.state += gain @ innovation
                    residual = np.eye(6)
                    residual[:, :3] -= gain
                    self.covariance = residual @ self.covariance @ residual.T + gain @ noise @ gain.T
                    self.last_seen = time_s
                elif time_s - self.last_seen > .24:
                    # Reacquisition after a long occlusion starts a new track.
                    self.reset()
                    return self.update(time_s, measurement)
        self.time = time_s
        return self.predict(time_s)

    def predict(self, time_s):
        if self.state is None or time_s - self.last_seen > .24:
            return None
        age = time_s - self.last_seen
        return Estimate(self.state[:3] + (time_s - self.time) * self.state[3:],
                        self.state[3:].copy(), float(age))


class RGBDPerception:
    """Filter runs on RGB and depth only; fixed-camera pose is calibration."""
    def __init__(self, scene, *, radius, noise_std=0., seed=0, renderer=None, period_s=.05, occlusions=()):
        if not isfinite(noise_std) or not 0 <= noise_std <= .03:
            raise ValueError("深度噪声标准差须在 0–0.03 m")
        self.scene = scene
        self.period_s = period_s
        self.camera = scene.model.camera(DEPTH_CAMERA).id
        self.radius = radius
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)
        self.tracker = SphereTracker(measurement_std=max(.0028, .45 * noise_std))
        self.renderer_owned = renderer is None
        self.renderer = renderer or mujoco.Renderer(scene.model, height=144, width=192)
        self.next_frame = 0.
        self.frames = 0
        self.detections = 0
        self.occlusions = tuple(occlusions)
        self.dropped_frames = 0

    def close(self):
        if self.renderer_owned:
            self.renderer.close()

    def estimate(self, time_s):
        if time_s + 1e-9 < self.next_frame:
            return self.tracker.predict(time_s)
        self.next_frame += self.period_s
        self.frames += 1
        if any(start <= time_s < end for start, end in self.occlusions):
            self.dropped_frames += 1
            return self.tracker.update(time_s, None)
        model, data = self.scene.model, self.scene.data
        self.renderer.update_scene(data, camera=DEPTH_CAMERA)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render()
        self.renderer.disable_depth_rendering()
        camera = data.cam_xpos[self.camera]
        rotation = data.cam_xmat[self.camera].reshape(3, 3)
        points = project_masked_points(rgb, depth, rotation, camera, model.cam_fovy[self.camera],
                                       self.noise_std, self.rng)
        center = sphere_center(points, camera, self.radius)
        self.detections += center is not None
        return self.tracker.update(time_s, center)
