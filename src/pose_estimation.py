import numpy as np
import cv2
from typing import Tuple, List
import logging


class PoseEstimator:
    """Handles pose estimation and point triangulation."""

    def __init__(self, config: dict):
        """
        Initialize pose estimator.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.camera_matrix = None
        self.logger = logging.getLogger(__name__)

    def set_camera_matrix(self, camera_matrix: np.ndarray) -> None:
        """
        Set camera calibration matrix.

        Args:
            camera_matrix: 3x3 camera matrix
        """
        self.camera_matrix = camera_matrix

    def estimate_pose(self, frame1, frame2, matches) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate relative pose between frames.

        Args:
            frame1: First frame
            frame2: Second frame
            matches: Feature
        Returns: Tuple of rotation and translation vectors
        """
        if not self.camera_matrix:
            raise ValueError("Camera matrix not set")

        # Extract keypoints
        kp1 = np.array([frame1.keypoints[m.queryIdx].pt for m in matches])
        kp2 = np.array([frame2.keypoints[m.trainIdx].pt for m in matches])

        # Estimate essential matrix
        E, _ = cv2.findEssentialMat(
            kp1, kp2, self.camera_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.0
        )

        # Recover pose from essential matrix
        _, R, t, _ = cv2.recoverPose(E, kp1, kp2, self.camera_matrix)

        # Convert rotation vector to rotation matrix
        R = cv2.Rodrigues(R)[0]

        return R, t
