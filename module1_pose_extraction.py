import cv2
import numpy as np
import mediapipe as mp
import math
import argparse

# Initialize MediaPipe Pose and Drawing
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# Define joint triplets (for angle calculation)
JOINTS = [
    (11, 13, 15),  # Left arm: Shoulder → Elbow → Wrist
    (12, 14, 16),  # Right arm: Shoulder → Elbow → Wrist
    (23, 25, 27),  # Left leg: Hip → Knee → Ankle
    (24, 26, 28)   # Right leg: Hip → Knee → Ankle
]


def compute_angle(p1, p2, p3):
    """Compute angle (in radians) formed by three points."""
    v1, v2 = np.array(p1) - np.array(p2), np.array(p3) - np.array(p2)
    return math.atan2(np.linalg.norm(np.cross(v1, v2)), np.dot(v1, v2))


def compute_joint_angles(landmarks, shape):
    """Compute joint angles for defined body parts."""
    h, w, _ = shape
    angles = []
    for a, b, c in JOINTS:
        p1 = [landmarks.landmark[a].x * w, landmarks.landmark[a].y * h, landmarks.landmark[a].z]
        p2 = [landmarks.landmark[b].x * w, landmarks.landmark[b].y * h, landmarks.landmark[b].z]
        p3 = [landmarks.landmark[c].x * w, landmarks.landmark[c].y * h, landmarks.landmark[c].z]
        angles.append(compute_angle(p1, p2, p3))
    return np.array(angles)


def draw_pose(img, landmarks):
    """Draw skeleton on image."""
    mp_drawing.draw_landmarks(img, landmarks, mp_pose.POSE_CONNECTIONS)




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--save", default="pose_out.png", help="Output image name")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print("ERROR: Image not found!")
        return

    with mp_pose.Pose(static_image_mode=True, model_complexity=2) as pose:
        results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if not results.pose_landmarks:
            print(" No person detected!")
            return

        draw_pose(img, results.pose_landmarks)
        cv2.imwrite(args.save, img)
        print(f" Skeleton saved as {args.save}")

        theta_init = compute_joint_angles(results.pose_landmarks, img.shape)
        print("\n🦾 Initial Joint Angles (θ_init):")
        print(theta_init)

        np.save("theta_init.npy", theta_init)
        print(" Angles saved to theta_init.npy")


if __name__ == "__main__":
    main()

