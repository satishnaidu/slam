#!/usr/bin/env python3
# main.py
import cv2
import numpy as np
import logging
import yaml
import argparse
import sys
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Union
from concurrent.futures import ThreadPoolExecutor
import threading
import queue

# Update imports to use relative imports
from src.visualization import Visualizer
from src.feature_processing import FeatureProcessor
from src.optimization import BundleAdjuster
from src.utils import CameraUtils, create_timestamp

class SLAMSystem:
    """Main SLAM system that handles camera feed and processing pipeline."""

    def __init__(self, config_path: str):
        """
        Initialize SLAM system with configuration.

        Args:
            config_path: Path to configuration YAML file
        """
        self.config = self._load_config(config_path)
        self.setup_logging()

        # Initialize components
        self.visualizer = Visualizer(self.config['visualization'])
        self.feature_processor = FeatureProcessor(self.config['features'])
        self.bundle_adjuster = BundleAdjuster(self.config['optimization'])

        # Camera setup
        self.camera_matrix, self.dist_coeffs = CameraUtils.load_camera_calibration(
            self.config['camera']['calibration_file']
        )

        # Processing queues
        self.frame_queue = queue.Queue(maxsize=30)
        self.result_queue = queue.Queue()

        # Threading setup
        self.is_running = threading.Event()
        self.executor = ThreadPoolExecutor(
            max_workers=self.config.get('system', {}).get('max_workers', 4)
        )

        # Performance monitoring
        self.frame_count = 0
        self.last_fps_time = datetime.now()
        self.fps = 0

        self.output_dir = "output"
        os.makedirs(self.output_dir, exist_ok=True)
        self.video_writer = None

        logging.info("SLAM system initialized successfully")

    def _load_config(self, config_path: str) -> Dict:
        """Load and validate configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)

            # Validate required configuration sections
            required_sections = ['camera', 'visualization', 'features', 'optimization']
            for section in required_sections:
                if section not in config:
                    raise ValueError(f"Missing required config section: {section}")

            return config
        except Exception as e:
            logging.error(f"Failed to load configuration: {str(e)}")
            sys.exit(1)

    def setup_logging(self):
        """Configure logging with appropriate format and level."""
        log_config = self.config.get('logging', {})
        logging.basicConfig(
            level=log_config.get('level', 'INFO'),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(f"slam_{create_timestamp()}.log")
            ]
        )

    def setup_camera(self) -> Optional[cv2.VideoCapture]:
        """Initialize camera capture with configured parameters."""
        camera_config = self.config['camera']

        try:
            # Try to open camera feed
            cap = cv2.VideoCapture(camera_config.get('device_id', 0))

            # Configure camera parameters
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_config['width'])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_config['height'])
            cap.set(cv2.CAP_PROP_FPS, camera_config['fps'])

            if not cap.isOpened():
                raise RuntimeError("Failed to open camera feed")

            return cap
        except Exception as e:
            logging.error(f"Camera setup failed: {str(e)}")
            return None

    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a single frame through the SLAM pipeline.

        Args:
            frame: Input frame as numpy array

        Returns:
            Dictionary containing processing results
        """
        try:
            # Undistort frame if configured
            if self.config['camera'].get('undistort', True):
                frame = cv2.undistort(
                    frame,
                    self.camera_matrix,
                    self.dist_coeffs
                )

            # Process frame to detect features
            feature_results = self.feature_processor.process_frame(frame)

            if not feature_results['frame_processed']:
                raise RuntimeError(f"Feature processing failed: {feature_results.get('error', 'unknown error')}")

            keypoints = feature_results['keypoints']
            descriptors = feature_results['descriptors']

            # Perform tracking and mapping
            tracking_result = self.track_and_map(frame, keypoints, descriptors)

            # Bundle adjustment if needed
            if self.should_perform_bundle_adjustment():
                self.bundle_adjuster.optimize()

            result= {
                'frame': frame,
                'keypoints': keypoints,
                'descriptors': descriptors,
                'pose': tracking_result.get('pose'),
                'map_points': tracking_result.get('map_points')
            }
            # Update visualization
            if self.visualizer:
                self.visualizer.update(result)

                # Save results
                self.save_results(result)

                # Save video frame with overlays
                self.save_video_frame(frame, keypoints)

            return result
        except Exception as e:
            logging.error(f"Frame processing failed: {str(e)}")
            return {'error': str(e)}

    def track_and_map(self, frame: np.ndarray, keypoints, descriptors) -> Dict:
        """Perform tracking and mapping."""
        # Implementation specific to your SLAM approach
        # This is a placeholder for your actual tracking and mapping logic
        return {'pose': None, 'map_points': None}

    def should_perform_bundle_adjustment(self) -> bool:
        """Determine if bundle adjustment should be performed."""
        # Add your logic here
        return False

    def update_fps(self):
        """Update FPS calculation."""
        current_time = datetime.now()
        time_diff = (current_time - self.last_fps_time).total_seconds()
        if time_diff >= 1.0:
            self.fps = self.frame_count / time_diff
            self.frame_count = 0
            self.last_fps_time = current_time
        self.frame_count += 1

    def process_camera_feed(self):
        """Process frames from camera feed."""
        while self.is_running.is_set():
            try:
                frame = self.frame_queue.get(timeout=1.0)
                result = self.process_frame(frame)
                self.result_queue.put(result)
            except queue.Empty:
                continue
            except Exception as e:
                logging.error(f"Frame processing error: {str(e)}")

    def run(self):
        """Main run loop for the SLAM system."""
        camera = self.setup_camera()
        if camera is None:
            return

        self.is_running.set()

        # Start processing thread
        processing_thread = threading.Thread(target=self.process_camera_feed)
        processing_thread.start()

        try:
            while True:
                ret, frame = camera.read()
                if not ret:
                    logging.error("Failed to read frame from camera")
                    break

                # Add frame to processing queue
                try:
                    self.frame_queue.put(frame, timeout=0.1)
                except queue.Full:
                    logging.warning("Frame processing queue is full")
                    continue

                # Get and visualize results
                try:
                    while not self.result_queue.empty():
                        result = self.result_queue.get_nowait()
                        if 'error' in result:
                            logging.warning(f"Processing error: {result['error']}")
                            continue

                        self.visualizer.update(result)
                except queue.Empty:
                    pass

                # Update and display FPS
                self.update_fps()
                cv2.putText(
                    frame,
                    f"FPS: {self.fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                # Check for quit command
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            logging.info("Received interrupt signal")
        finally:
            # Cleanup
            self.is_running.clear()
            processing_thread.join()
            camera.release()
            cv2.destroyAllWindows()
            self.executor.shutdown()
            logging.info("SLAM system shutdown complete")

    def save_results(self, result):
        """Save keypoints, descriptors, pose, and map points to a JSON file."""
        frame_number = self.frame_count
        output_file = os.path.join(self.output_dir, f"frame_{frame_number:04d}.json")
        data = {
            'keypoints': [kp.pt for kp in result['keypoints']],
            'descriptors': result['descriptors'].tolist(),
            'pose': result['pose'],
            'map_points': result['map_points']
        }
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=4)

    def save_video_frame(self, frame, keypoints):
        """Save video with overlays."""
        for kp in keypoints:
            cv2.circle(frame, (int(kp.pt[0]), int(kp.pt[1])), 3, (0, 255, 0), -1)

        if self.video_writer is None:
            height, width = frame.shape[:2]
            self.video_writer = cv2.VideoWriter(
                os.path.join(self.output_dir, "output.avi"),
                cv2.VideoWriter_fourcc(*'XVID'),
                30,
                (width, height)
            )
        self.video_writer.write(frame)

    def shutdown(self):
        """Shutdown the SLAM system and release resources."""
        if self.video_writer:
            self.video_writer.release()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="SLAM System with Camera Feed")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yml",
        help="Path to configuration file"
    )
    return parser.parse_args()



if __name__ == "__main__":
    args = parse_args()

    try:
        slam_system = SLAMSystem(args.config)
        slam_system.run()
    except Exception as e:
        logging.error(f"System error: {str(e)}")
        sys.exit(1)
