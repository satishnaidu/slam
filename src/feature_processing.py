# slam/feature_processing.py
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging


class FeatureProcessor:
    """Handles feature detection and processing."""

    def __init__(self, config: Dict):
        """
        Initialize feature processor with configuration.

        Args:
            config: Feature processing configuration dictionary
        """
        self.config = config

        # Initialize ORB detector
        self.detector = cv2.ORB_create(
            nfeatures=config.get('max_features', 1000),
            scaleFactor=config.get('scale_factor', 1.2),
            nlevels=config.get('n_levels', 8)
        )

        # Initialize matcher
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # Initialize logger
        self.logger = logging.getLogger(__name__)
        self.logger.info("Feature processor initialized")

    def detect_and_compute(self, frame: np.ndarray) -> Tuple[List, Optional[np.ndarray]]:
        """
        Detect and compute features in the frame.

        Args:
            frame: Input frame as numpy array

        Returns:
            Tuple of (keypoints, descriptors)
        """
        try:
            if frame is None:
                raise ValueError("Input frame is None")

            # Convert to grayscale if needed
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

            # Detect and compute features
            keypoints, descriptors = self.detector.detectAndCompute(gray, None)

            # Filter keypoints based on size if configured
            min_size = self.config.get('min_keypoint_size', 0)
            if min_size > 0 and keypoints:
                valid_points = [i for i, kp in enumerate(keypoints) if kp.size >= min_size]
                keypoints = [keypoints[i] for i in valid_points]
                if descriptors is not None:
                    descriptors = descriptors[valid_points]

            self.logger.debug(f"Detected {len(keypoints)} features")
            return keypoints, descriptors

        except Exception as e:
            self.logger.error(f"Feature detection error: {str(e)}")
            return [], None

    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List:
        """
        Match features between two sets of descriptors.

        Args:
            desc1: First set of descriptors
            desc2: Second set of descriptors

        Returns:
            List of matches
        """
        try:
            if desc1 is None or desc2 is None:
                return []

            matches = self.matcher.match(desc1, desc2)

            # Sort matches by distance
            matches = sorted(matches, key=lambda x: x.distance)

            # Filter matches based on distance threshold
            max_distance = self.config.get('max_match_distance', 50)
            matches = [m for m in matches if m.distance < max_distance]

            self.logger.debug(f"Found {len(matches)} matches")
            return matches

        except Exception as e:
            self.logger.error(f"Feature matching error: {str(e)}")
            return []

    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a single frame.

        Args:
            frame: Input frame

        Returns:
            Dictionary containing processing results
        """
        try:
            keypoints, descriptors = self.detect_and_compute(frame)

            return {
                'keypoints': keypoints,
                'descriptors': descriptors,
                'frame_processed': True
            }

        except Exception as e:
            self.logger.error(f"Frame processing error: {str(e)}")
            return {
                'keypoints': [],
                'descriptors': None,
                'frame_processed': False,
                'error': str(e)
            }

    # Alias for backward compatibility
    process_image = process_frame
