# slam/visualization.py
import cv2
import numpy as np
from typing import Dict, List, Optional
import logging
from pathlib import Path
from datetime import datetime


class Visualizer:
    """
    Handles real-time visualization of SLAM results.
    """

    def __init__(self, config: Dict):
        """
        Initialize visualizer with configuration.

        Args:
            config: Visualization configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Window settings
        self.window_name = config.get('window_name', 'SLAM Visualization')
        self.enabled = config.get('enabled', True)

        # Visualization parameters
        self.show_keypoints = config.get('show_keypoints', True)
        self.show_trajectory = config.get('show_trajectory', True)
        self.point_size = config.get('point_size', 2)
        self.trajectory_color = tuple(config.get('trajectory_color', (0, 0, 255)))  # BGR
        self.keyframe_color = tuple(config.get('keyframe_color', (0, 255, 0)))

        # Initialize visualization state
        self.trajectory_points = []
        self.current_frame = None

        # Create window if enabled
        if self.enabled:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        self.logger.info("Visualizer initialized")

    def update(self, result: Dict) -> None:
        """
        Update visualization with new results.

        Args:
            result: Dictionary containing processing results
                - frame: Current frame
                - keypoints: Detected keypoints
                - pose: Current camera pose
                - map_points: 3D map points
        """
        if not self.enabled:
            return

        try:
            # Get frame from results
            frame = result.get('frame')
            if frame is None:
                return

            # Create a copy for visualization
            display_frame = frame.copy()

            # Draw keypoints
            if self.show_keypoints and 'keypoints' in result:
                self._draw_keypoints(display_frame, result['keypoints'])

            # Update and draw trajectory
            if self.show_trajectory and 'pose' in result:
                self._update_trajectory(result['pose'])
                self._draw_trajectory(display_frame)

            # Draw map points
            if 'map_points' in result and result['map_points'] is not None:
                self._draw_map_points(display_frame, result['map_points'])

            # Add text overlays
            self._add_info_overlay(display_frame, result)

            # Show the frame
            cv2.imshow(self.window_name, display_frame)

            # Save frame if configured
            if self.config.get('save_frames', False):
                self._save_frame(display_frame)

        except Exception as e:
            self.logger.error(f"Visualization update error: {str(e)}")

    def _draw_keypoints(self, frame: np.ndarray, keypoints: List) -> None:
        """Draw keypoints on the frame."""
        try:
            if keypoints:
                for kp in keypoints:
                    pt = tuple(map(int, kp.pt))
                    cv2.circle(frame, pt, self.point_size, self.keyframe_color, -1)
        except Exception as e:
            self.logger.error(f"Error drawing keypoints: {str(e)}")

    def _update_trajectory(self, pose: Optional[np.ndarray]) -> None:
        """Update trajectory with new pose."""
        if pose is not None:
            try:
                # Extract translation from pose
                translation = pose[:3, 3]
                self.trajectory_points.append(translation)
            except Exception as e:
                self.logger.error(f"Error updating trajectory: {str(e)}")

    def _draw_trajectory(self, frame: np.ndarray) -> None:
        """Draw camera trajectory on the frame."""
        if len(self.trajectory_points) > 1:
            try:
                points = np.array(self.trajectory_points, dtype=np.int32)
                cv2.polylines(frame, [points], False, self.trajectory_color, 2)
            except Exception as e:
                self.logger.error(f"Error drawing trajectory: {str(e)}")

    def _draw_map_points(self, frame: np.ndarray, map_points: np.ndarray) -> None:
        """Draw 3D map points on the frame."""
        try:
            if map_points is not None:
                for point in map_points:
                    if point.shape[0] >= 2:
                        pt = tuple(map(int, point[:2]))
                        cv2.circle(frame, pt, 1, (0, 255, 0), -1)
        except Exception as e:
            self.logger.error(f"Error drawing map points: {str(e)}")

    def _add_info_overlay(self, frame: np.ndarray, result: Dict) -> None:
        """Add information overlay to the frame."""
        try:
            # Add timestamp
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)

            # Add number of keypoints
            if 'keypoints' in result:
                n_keypoints = len(result['keypoints'])
                cv2.putText(frame, f"Keypoints: {n_keypoints}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        except Exception as e:
            self.logger.error(f"Error adding info overlay: {str(e)}")

    def _save_frame(self, frame: np.ndarray) -> None:
        """Save frame to disk if configured."""
        if self.config.get('save_frames', False):
            try:
                save_dir = Path(self.config.get('save_path', 'output/frames'))
                save_dir.mkdir(parents=True, exist_ok=True)

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filepath = save_dir / f"frame_{timestamp}.jpg"
                cv2.imwrite(str(filepath), frame)
            except Exception as e:
                self.logger.error(f"Error saving frame: {str(e)}")

    def close(self) -> None:
        """Clean up visualization resources."""
        if self.enabled:
            cv2.destroyAllWindows()
