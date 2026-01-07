# calibrate_camera.py
import numpy as np
import cv2
import glob
import yaml
from datetime import datetime
import argparse
import logging


class CameraCalibrator:
    def __init__(self, checkerboard_size=(9, 6), square_size=0.025):
        """
        Initialize camera calibrator.

        Args:
            checkerboard_size: Tuple of (columns, rows) of checkerboard corners
            square_size: Size of checkerboard squares in meters
        """
        self.checkerboard_size = checkerboard_size
        self.square_size = square_size
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        # Prepare object points
        self.objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size

        self.objpoints = []  # 3D points in real world space
        self.imgpoints = []  # 2D points in image plane

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def capture_calibration_images(self, num_images=20):
        """Capture images from camera for calibration."""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            self.logger.error("Failed to open camera")
            return False

        images_captured = 0
        last_capture_time = datetime.now()

        while images_captured < num_images:
            ret, frame = cap.read()
            if not ret:
                continue

            display_frame = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ret, corners = cv2.findChessboardCorners(gray, self.checkerboard_size, None)

            if ret:
                cv2.drawChessboardCorners(display_frame, self.checkerboard_size, corners, ret)

                # Add time delay between captures
                current_time = datetime.now()
                if (current_time - last_capture_time).seconds >= 2:  # 2 second delay
                    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
                    self.objpoints.append(self.objp)
                    self.imgpoints.append(corners2)

                    images_captured += 1
                    last_capture_time = current_time
                    self.logger.info(f"Captured image {images_captured}/{num_images}")

            # Display info on frame
            cv2.putText(display_frame, f"Captured: {images_captured}/{num_images}",
                        (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow('Calibration', display_frame)

            key = cv2.waitKey(1)
            if key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        return True

    def calibrate(self):
        """Perform camera calibration."""
        if not self.imgpoints:
            self.logger.error("No calibration images available")
            return None

        # Get camera resolution from first image
        ret, frame = cv2.VideoCapture(0).read()
        if not ret:
            self.logger.error("Failed to get camera resolution")
            return None

        height, width = frame.shape[:2]

        # Perform calibration
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, (width, height), None, None)

        if not ret:
            self.logger.error("Calibration failed")
            return None

        # Calculate reprojection error
        mean_error = 0
        for i in range(len(self.objpoints)):
            imgpoints2, _ = cv2.projectPoints(self.objpoints[i], rvecs[i], tvecs[i], mtx, dist)
            error = cv2.norm(self.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error

        self.logger.info(f"Mean reprojection error: {mean_error / len(self.objpoints)}")

        return {
            'camera_matrix': mtx.tolist(),
            'distortion_coefficients': dist.ravel().tolist(),
            'resolution': {'width': width, 'height': height},
            'calibration_date': datetime.now().strftime("%Y-%m-%d"),
            'camera_model': "pinhole",
            'reprojection_error': float(mean_error / len(self.objpoints))
        }

    def save_calibration(self, calibration_data, output_file):
        """Save calibration data to YAML file."""
        try:
            with open(output_file, 'w') as f:
                yaml.dump(calibration_data, f)
            self.logger.info(f"Calibration saved to {output_file}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save calibration: {str(e)}")
            return False


def main():
    parser = argparse.ArgumentParser(description='Camera Calibration Tool')
    parser.add_argument('--output', default='config/camera_calibration.yaml',
                        help='Output calibration file path')
    parser.add_argument('--images', type=int, default=20,
                        help='Number of calibration images to capture')
    parser.add_argument('--squares', type=int, nargs=2, default=[9, 6],
                        help='Number of squares in checkerboard (columns rows)')
    parser.add_argument('--square-size', type=float, default=0.025,
                        help='Size of checkerboard squares in meters')

    args = parser.parse_args()

    calibrator = CameraCalibrator(
        checkerboard_size=(args.squares[0], args.squares[1]),
        square_size=args.square_size
    )

    print("Starting camera calibration...")
    print("Please show the checkerboard pattern from different angles.")
    print("Press 'q' to quit capturing.")

    if calibrator.capture_calibration_images(args.images):
        calibration_data = calibrator.calibrate()
        if calibration_data:
            calibrator.save_calibration(calibration_data, args.output)


if __name__ == '__main__':
    main()
