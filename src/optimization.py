import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from typing import List, Tuple, Dict
import logging
from dataclasses import dataclass
import cv2


@dataclass
class OptimizationResult:
    """
    Container for optimization results.

    Attributes:
        success (bool): Whether optimization succeeded
        cost (float): Final cost value
        iterations (int): Number of iterations performed
        execution_time (float): Time taken for optimization
    """
    success: bool
    cost: float
    iterations: int
    execution_time: float


class BundleAdjuster:
    """
    Handles bundle adjustment optimization using Levenberg-Marquardt algorithm.

    This class implements sparse bundle adjustment to jointly optimize camera poses
    and 3D point positions by minimizing reprojection error.
    """

    def __init__(self, config: Dict):
        """
        Initialize bundle adjuster with configuration.

        Args:
            config: Configuration dictionary containing optimization parameters
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.camera_matrix = None
        self.min_points_visible = config.get('min_points_visible', 20)
        self.robust_threshold = config.get('robust_threshold', 5.0)
        self.max_iterations = config.get('max_iterations', 100)

    def set_camera_matrix(self, camera_matrix: np.ndarray) -> None:
        """
        Set camera calibration matrix.

        Args:
            camera_matrix: 3x3 camera intrinsic matrix
        """
        self.camera_matrix = camera_matrix

    def optimize(self, keyframes: List, points_3d: List[np.ndarray]) -> OptimizationResult:
        """
        Perform bundle adjustment optimization.

        Args:
            keyframes: List of keyframes to optimize
            points_3d: List of 3D points to optimize

        Returns:
            OptimizationResult containing optimization statistics

        Raises:
            ValueError: If insufficient data for optimization
        """
        import time
        start_time = time.time()

        if len(keyframes) < 2 or len(points_3d) < self.min_points_visible:
            raise ValueError("Insufficient data for bundle adjustment")

        try:
            # Pack parameters into vector
            initial_params = self._pack_parameters(keyframes, points_3d)

            # Run optimization
            result = least_squares(
                fun=self._compute_residuals,
                x0=initial_params,
                method='trf',
                loss='huber',
                ftol=1e-4,
                max_nfev=self.max_iterations,
                args=(keyframes, points_3d),
                verbose=2
            )

            # Update parameters with optimized values
            self._unpack_parameters(result.x, keyframes, points_3d)

            execution_time = time.time() - start_time

            optimization_result = OptimizationResult(
                success=result.success,
                cost=result.cost,
                iterations=result.nfev,
                execution_time=execution_time
            )

            self.logger.info(f"Bundle adjustment completed: {optimization_result}")
            return optimization_result

        except Exception as e:
            self.logger.error(f"Bundle adjustment failed: {str(e)}")
            raise

    def _compute_residuals(self, params: np.ndarray, keyframes: List,
                           points_3d: List[np.ndarray]) -> np.ndarray:
        """
        Compute reprojection error residuals.

        Args:
            params: Parameter vector containing poses and points
            keyframes: List of keyframes
            points_3d: List of 3D points

        Returns:
            Array of residuals
        """
        n_cameras = len(keyframes)
        n_points = len(points_3d)

        # Extract camera poses and 3D points from params
        camera_params = params[:n_cameras * 6].reshape((n_cameras, 6))
        points_3d = params[n_cameras * 6:].reshape((n_points, 3))

        residuals = []

        for i, frame in enumerate(keyframes):
            # Get camera pose
            R = Rotation.from_rotvec(camera_params[i, :3]).as_matrix()
            t = camera_params[i, 3:].reshape(3, 1)

            # Project points
            for j, point_3d in enumerate(points_3d):
                if self._is_point_visible(point_3d, frame):
                    projected_point = self._project_point(point_3d, R, t)
                    measured_point = frame.keypoints[j]
                    residuals.extend(projected_point - measured_point)

        return np.array(residuals)

    def _pack_parameters(self, keyframes: List, points_3d: List[np.ndarray]) -> np.ndarray:
        """
        Pack parameters into optimization vector.

        Args:
            keyframes: List of keyframes
            points_3d: List of 3D points

        Returns:
            Parameter vector
        """
        params = []

        # Pack camera poses
        for frame in keyframes:
            R = frame.pose[:3, :3]
            t = frame.pose[:3, 3]
            rotvec = Rotation.from_matrix(R).as_rotvec()
            params.extend(rotvec)
            params.extend(t)

        # Pack 3D points
        for point in points_3d:
            params.extend(point)

        return np.array(params)

    def _unpack_parameters(self, params: np.ndarray, keyframes: List,
                           points_3d: List[np.ndarray]) -> None:
        """
        Unpack optimization results back to frames and points.

        Args:
            params: Optimized parameter vector
            keyframes: List of keyframes to update
            points_3d: List of 3D points to update
        """
        n_cameras = len(keyframes)
        n_points = len(points_3d)

        # Unpack camera poses
        camera_params = params[:n_cameras * 6].reshape((n_cameras, 6))
        for i, frame in enumerate(keyframes):
            R = Rotation.from_rotvec(camera_params[i, :3]).as_matrix()
            t = camera_params[i, 3:]
            frame.pose[:3, :3] = R
            frame.pose[:3, 3] = t

        # Unpack 3D points
        points_params = params[n_cameras * 6:].reshape((n_points, 3))
        for i in range(n_points):
            points_3d[i] = points_params[i]

    def _project_point(self, point_3d: np.ndarray, R: np.ndarray,
                       t: np.ndarray) -> np.ndarray:
        """
        Project 3D point onto image plane.

        Args:
            point_3d: 3D point coordinates
            R: Rotation matrix
            t: Translation vector

        Returns:
            2D projected point
        """
        # Transform point to camera frame
        point_cam = R @ point_3d + t

        # Project to image plane
        point_img = self.camera_matrix @ point_cam
        point_img = point_img[:2] / point_img[2]

        return point_img

    def _is_point_visible(self, point_3d: np.ndarray, frame) -> bool:
        """
        Check if 3D point is visible in frame.

        Args:
            point_3d: 3D point coordinates
            frame: Camera frame

        Returns:
            bool: Whether point is visible
        """
        # Transform point to camera frame
        point_cam = frame.pose[:3, :3] @ point_3d + frame.pose[:3, 3]

        # Check if point is in front of camera
        if point_cam[2] <= 0:
            return False

        # Project point
        point_img = self.camera_matrix @ point_cam
        point_img = point_img[:2] / point_cam[2]

        # Check if point is within image bounds
        height, width = frame.image.shape
        return (0 <= point_img[0] < width and 0 <= point_img[1] < height)
