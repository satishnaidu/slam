import logging
import yaml
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
from datetime import datetime
import os
import json
from concurrent.futures import ThreadPoolExecutor
import hashlib
from functools import wraps
import time


class ConfigurationError(Exception):
    """Custom exception for configuration-related errors."""
    pass


class ValidationError(Exception):
    """Custom exception for data validation errors."""
    pass


def setup_logging(config: Dict) -> logging.Logger:
    """
    Setup logging configuration with rotation and multiple handlers.

    Args:
        config: Logging configuration dictionary containing:
               - level: Logging level
               - format: Log message format
               - file: Log file path
               - max_bytes: Maximum bytes per file
               - backup_count: Number of backup files

    Returns:
        Configured logger instance

    Raises:
        ConfigurationError: If logging configuration is invalid
    """
    try:
        # Create logs directory if it doesn't exist
        log_path = Path(config['file'])
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # Setup handlers
        handlers = [
            logging.StreamHandler(),  # Console handler
            logging.handlers.RotatingFileHandler(
                filename=str(log_path),
                maxBytes=config.get('max_bytes', 10485760),  # 10MB default
                backupCount=config.get('backup_count', 5)
            )
        ]

        # Setup formatting
        formatter = logging.Formatter(
            config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )

        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(config.get('level', logging.INFO))

        # Apply formatting to handlers
        for handler in handlers:
            handler.setFormatter(formatter)
            root_logger.addHandler(handler)

        logger = logging.getLogger(__name__)
        logger.info("Logging system initialized successfully")
        return logger

    except Exception as e:
        raise ConfigurationError(f"Failed to configure logging: {str(e)}")


def load_config(config_path: str) -> Dict:
    """
    Load and validate configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file not found
        ConfigurationError: If config is invalid
    """
    try:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path) as f:
            config = yaml.safe_load(f)

        # Validate required configuration sections
        required_sections = [
            'system', 'logging', 'feature_detection',
            'pose_estimation', 'optimization', 'keyframe'
        ]

        missing_sections = [
            section for section in required_sections
            if section not in config
        ]

        if missing_sections:
            raise ConfigurationError(
                f"Missing required configuration sections: {missing_sections}"
            )

        return config

    except yaml.YAMLError as e:
        raise ConfigurationError(f"Invalid YAML format: {str(e)}")
    except Exception as e:
        raise ConfigurationError(f"Configuration error: {str(e)}")


def timing_decorator(func):
    """
    Decorator to measure and log function execution time.

    Args:
        func: Function to be timed

    Returns:
        Wrapped function with timing functionality
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()

        logger = logging.getLogger(__name__)
        logger.debug(
            f"Function {func.__name__} took {end_time - start_time:.4f} seconds"
        )
        return result

    return wrapper


class ImageUtils:
    """Utility class for image processing operations."""

    @staticmethod
    def load_image(path: str) -> Optional[np.ndarray]:
        """
        Safely load an image file.

        Args:
            path: Path to image file

        Returns:
            Loaded image or None if failed
        """
        try:
            image = cv2.imread(path)
            if image is None:
                raise ValueError(f"Failed to load image: {path}")
            return image
        except Exception as e:
            logging.error(f"Error loading image {path}: {str(e)}")
            return None

    @staticmethod
    def resize_image(image: np.ndarray,
                     max_size: int = 1024) -> np.ndarray:
        """
        Resize image maintaining aspect ratio.

        Args:
            image: Input image
            max_size: Maximum dimension size

        Returns:
            Resized image
        """
        height, width = image.shape[:2]
        if max(height, width) <= max_size:
            return image

        scale = max_size / max(height, width)
        new_size = (int(width * scale), int(height * scale))

        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

    @staticmethod
    def normalize_image(image: np.ndarray) -> np.ndarray:
        """
        Normalize image values to [0, 1] range.

        Args:
            image: Input image

        Returns:
            Normalized image
        """
        return (image - image.min()) / (image.max() - image.min())


class CameraUtils:
    """Utility functions for camera operations."""

    @staticmethod
    def load_camera_calibration(calibration_file: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load camera calibration parameters.

        Args:
            calibration_file: Path to calibration YAML file

        Returns:
            Tuple of (camera_matrix, distortion_coefficients)
        """
        try:
            if not os.path.exists(calibration_file):
                raise FileNotFoundError(f"Calibration file not found: {calibration_file}")

            with open(calibration_file, 'r') as f:
                calibration = yaml.safe_load(f)

            # Convert nested lists to numpy arrays manually
            camera_matrix_list = calibration['camera_matrix']
            camera_matrix = np.array([
                [float(x) for x in row]
                for row in camera_matrix_list
            ], dtype=np.float64)

            dist_coeffs = np.array([
                float(x) for x in calibration['distortion_coefficients']
            ], dtype=np.float64)

            # Validate the shapes
            if camera_matrix.shape != (3, 3):
                raise ValueError("Invalid camera matrix shape")
            if len(dist_coeffs) != 5:
                raise ValueError("Invalid distortion coefficients length")

            logging.info("Camera calibration loaded successfully")
            return camera_matrix, dist_coeffs

        except Exception as e:
            logging.error(f"Failed to load camera calibration: {str(e)}")
            # Return default values
            default_matrix = np.array([
                [1000.0, 0.0, 640.0],
                [0.0, 1000.0, 360.0],
                [0.0, 0.0, 1.0]
            ], dtype=np.float64)
            default_dist = np.zeros(5, dtype=np.float64)
            logging.warning("Using default calibration parameters")
            return default_matrix, default_dist

    @staticmethod
    def save_camera_calibration(path: str,
                                camera_matrix: np.ndarray,
                                dist_coeffs: np.ndarray) -> None:
        """
        Save camera calibration parameters.

        Args:
            path: Output path
            camera_matrix: Camera matrix
            dist_coeffs: Distortion coefficients
        """
        np.savez(path, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)


class DataUtils:
    """Utility class for data handling operations."""

    @staticmethod
    def save_trajectory(path: str,
                        timestamps: list,
                        poses: list) -> None:
        """
        Save camera trajectory to file.

        Args:
            path: Output path
            timestamps: List of timestamps
            poses: List of camera poses
        """
        data = {
            'timestamps': timestamps,
            'poses': [pose.tolist() for pose in poses]
        }

        with open(path, 'w') as f:
            json.dump(data, f)

    @staticmethod
    def load_trajectory(path: str) -> Tuple[list, list]:
        """
        Load camera trajectory from file.

        Args:
            path: Path to trajectory file

        Returns:
            Tuple of timestamps and poses
        """
        with open(path, 'r') as f:
            data = json.load(f)

        return data['timestamps'], [np.array(pose) for pose in data['poses']]

    @staticmethod
    def compute_checksum(file_path: str) -> str:
        """
        Compute SHA-256 checksum of file.

        Args:
            file_path: Path to file

        Returns:
            Hexadecimal checksum string
        """
        sha256_hash = hashlib.sha256()

        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)

        return sha256_hash.hexdigest()


class ValidationUtils:
    """Utility class for data validation."""

    @staticmethod
    def validate_pose_matrix(pose: np.ndarray) -> bool:
        """
        Validate camera pose matrix.

        Args:
            pose: 4x4 pose matrix

        Returns:
            True if valid, False otherwise
        """
        if pose.shape != (4, 4):
            return False

        # Check rotation matrix properties
        R = pose[:3, :3]
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            return False

        if not np.allclose(np.linalg.det(R), 1.0, atol=1e-6):
            return False

        return True

    @staticmethod
    def validate_camera_matrix(matrix: np.ndarray) -> bool:
        """
        Validate camera calibration matrix.

        Args:
            matrix: Camera matrix

        Returns:
            True if valid, False otherwise
        """
        if matrix.shape != (3, 3):
            return False

        # Check basic properties
        if matrix[0, 1] != 0 or matrix[1, 0] != 0:
            return False

        if matrix[2, 0] != 0 or matrix[2, 1] != 0 or matrix[2, 2] != 1:
            return False

        # Check focal lengths and principal point are reasonable
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            return False

        return True


class ThreadingUtils:
    """Utility class for thread management."""

    @staticmethod
    def parallel_process(func: callable,
                         items: list,
                         max_workers: int = None) -> list:
        """
        Process items in parallel using thread pool.

        Args:
            func: Function to apply to each item
            items: List of items to process
            max_workers: Maximum number of worker threads

        Returns:
            List of results
        """
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(func, items))
        return results


def create_timestamp() -> str:
    """
    Create formatted timestamp string.

    Returns:
        Formatted timestamp
    """
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def ensure_directory(path: str) -> Path:
    """
    Ensure directory exists, create if necessary.

    Args:
        path: Directory path

    Returns:
        Path object for directory
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_memory_usage() -> Dict[str, float]:
    """
    Get current memory usage statistics.

    Returns:
        Dictionary with memory usage information
    """
    import psutil
    process = psutil.Process()
    memory_info = process.memory_info()

    return {
        'rss': memory_info.rss / 1024 / 1024,  # RSS in MB
        'vms': memory_info.vms / 1024 / 1024,  # VMS in MB
        'percent': process.memory_percent()
    }


def setup_environment() -> None:
    """
    Setup environment variables and global settings.
    """
    # Set OpenCV threading optimizations
    cv2.setNumThreads(4)

    # Set numpy print options
    np.set_printoptions(precision=6, suppress=True)

    # Set random seed for reproducibility
    np.random.seed(42)
