import numpy as np
import cv2
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import yaml

from .feature_processing import FeatureProcessor
from .pose_estimation import PoseEstimator
from .optimization import BundleAdjuster
from .visualization import Visualizer
from .utils import setup_logging, load_config


@dataclass
class Frame:
    """
    Represents a single frame in the SLAM system.

    Attributes:
        id (int): Unique identifier for the frame
        timestamp (float): Timestamp of frame capture
        image (np.ndarray): Grayscale image data
        keypoints (np.ndarray): Detected keypoint coordinates
        descriptors (np.ndarray): Feature descriptors
        pose (np.ndarray): 4x4 camera pose matrix
        is_keyframe (bool): Whether frame is selected as keyframe
    """
    id: int
    timestamp: float
    image: np.ndarray
    keypoints: Optional[np.ndarray] = None
    descriptors: Optional[np.ndarray] = None
    pose: Optional[np.ndarray] = None
    is_keyframe: bool = False


class SLAM:
    """
    Main SLAM system implementation with thread-safe operations.

    This class coordinates all SLAM components including feature detection,
    pose estimation, mapping, and optimization.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize SLAM system with configuration.

        Args:
            config_path: Path to configuration YAML file
        """
        self.config = load_config(config_path)
        self.logger = setup_logging(self.config['logging'])

        # Initialize components
        self.feature_processor = FeatureProcessor(self.config['feature_detection'])
        self.pose_estimator = PoseEstimator(self.config['pose_estimation'])
        self.bundle_adjuster = BundleAdjuster(self.config['optimization'])
        self.visualizer = Visualizer(self.config['visualization'])

        # Initialize state
        self.frames: List[Frame] = []
        self.keyframes: List[Frame] = []
        self.points_3d: List[np.ndarray] = []
        self.camera_matrix: Optional[np.ndarray] = None
        self.is_initialized: bool = False

        # Thread pool for parallel processing
        self.thread_pool = ThreadPoolExecutor(
            max_workers=self.config['system']['max_workers']
        )

        self.logger.info("SLAM system initialized successfully")

    def initialize_camera(self, camera_matrix: np.ndarray) -> None:
        """
        Initialize camera intrinsics.

        Args:
            camera_matrix: 3x3 camera calibration matrix

        Raises:
            ValueError: If camera matrix has invalid shape or values
        """
        if camera_matrix.shape != (3, 3):
            raise ValueError("Camera matrix must be 3x3")

        self.camera_matrix = camera_matrix
        self.pose_estimator.set_camera_matrix(camera_matrix)
        self.is_initialized = True
        self.logger.info("Camera parameters initialized")

    def process_frame(self, image: np.ndarray, timestamp: float) -> None:
        """
        Process a new frame through the SLAM pipeline.

        Args:
            image: Input image (grayscale)
            timestamp: Frame capture timestamp

        Raises:
            RuntimeError: If system not initialized
            ValueError: If image is invalid
        """
        if not self.is_initialized:
            raise RuntimeError("SLAM system not initialized")

        if image is None or image.size == 0:
            raise ValueError("Invalid image input")

        try:
            # Create new frame
            current_frame = Frame(
                id=len(self.frames),
                timestamp=timestamp,
                image=image
            )

            # Detect features
            self._process_features(current_frame)

            if self.frames:
                # Match with previous frame
                matches = self.feature_processor.match_features(
                    self.frames[-1], current_frame
                )

                # Estimate pose
                R, t = self.pose_estimator.estimate_pose(
                    self.frames[-1], current_frame, matches
                )

                # Update pose
                current_frame.pose = self._update_pose(R, t)

                # Triangulate new points
                new_points = self.pose_estimator.triangulate_points(
                    self.frames[-1], current_frame, matches
                )
                self.points_3d.extend(new_points)

                # Check if should be keyframe
                if self._should_be_keyframe(current_frame):
                    current_frame.is_keyframe = True
                    self.keyframes.append(current_frame)

                    # Run bundle adjustment
                    self._optimize_map()

            else:
                # First frame
                current_frame.pose = np.eye(4)
                current_frame.is_keyframe = True
                self.keyframes.append(current_frame)

            self.frames.append(current_frame)
            self.logger.debug(f"Processed frame {current_frame.id}")

        except Exception as e:
            self.logger.error(f"Error processing frame: {str(e)}")
            raise

    def _process_features(self, frame: Frame) -> None:
        """
        Detect features in frame using thread pool.

        Args:
            frame: Input frame
        """
        future = self.thread_pool.submit(
            self.feature_processor.detect_features, frame
        )
        frame.keypoints, frame.descriptors = future.result()

    def _should_be_keyframe(self, frame: Frame) -> bool:
        """
        Determine if frame should be selected as keyframe.

        Args:
            frame: Input frame

        Returns:
            bool: True if frame should be keyframe
        """
        if not self.keyframes:
            return True

        # Check number of tracked points
        min_tracked = self.config['keyframe']['min_tracked_points']
        tracked_points = self.feature_processor.count_tracked_points(
            self.keyframes[-1], frame
        )

        # Check baseline distance
        min_baseline = self.config['keyframe']['min_baseline']
        baseline = np.linalg.norm(
            frame.pose[:3, 3] - self.keyframes[-1].pose[:3, 3]
        )

        return tracked_points < min_tracked or baseline > min_baseline

    def _optimize_map(self) -> None:
        """Run bundle adjustment optimization on keyframes and map points."""
        if len(self.keyframes) < 2:
            return

        try:
            self.bundle_adjuster.optimize(
                self.keyframes[-10:],  # Optimize last 10 keyframes
                self.points_3d
            )
            self.logger.info("Bundle adjustment completed")

        except Exception as e:
            self.logger.error(f"Bundle adjustment failed: {str(e)}")

    def _update_pose(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Update pose by accumulating motion.

        Args:
            R: Rotation matrix
            t: Translation vector

        Returns:
            np.ndarray: Updated 4x4 pose matrix
        """
        current_pose = np.eye(4)
        current_pose[:3, :3] = R
        current_pose[:3, 3] = t.ravel()

        return self.frames[-1].pose @ current_pose

    def get_camera_trajectory(self) -> np.ndarray:
        """
        Get camera trajectory as array of positions.

        Returns:
            np.ndarray: Nx3 array of camera positions
        """
        return np.array([frame.pose[:3, 3] for frame in self.frames])

    def get_map_points(self) -> np.ndarray:
        """
        Get current map points.

        Returns:
            np.ndarray: Nx3 array of 3D points
        """
        return np.array(self.points_3d)

    def visualize(self) -> None:
        """Visualize current state of SLAM system."""
        self.visualizer.visualize(
            self.frames,
            self.keyframes,
            self.points_3d
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.thread_pool.shutdown()
        self.logger.info("SLAM system shut down")
