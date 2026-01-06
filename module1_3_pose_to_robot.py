import cv2
import math
import numpy as np
import mediapipe as mp
import argparse

mp_pose = mp.solutions.pose # Import the Pose estimation module from MediaPipe
mp_drawing = mp.solutions.drawing_utils

# Joint triplets for angle computation
SELECTED_JOINTS = [
    (11, 13, 15),  # Left Shoulder → Elbow → Wrist
    (12, 14, 16),  # Right Shoulder → Elbow → Wrist
    (23, 25, 27),  # Left Hip → Knee → Ankle
    (24, 26, 28)   # Right Hip → Knee → Ankle
]


def get_angle(p1, p2, p3):
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)

    cross = np.cross(v1, v2)
    dot = np.dot(v1, v2)

    angle = math.atan2(np.linalg.norm(cross), dot)
    return angle


def select_largest_person(landmarks_list, image_shape):
    best_index = -1
    best_area = -1
    h, w, _ = image_shape

    for i, lm in enumerate(landmarks_list):
        xs = [p.x * w for p in lm.landmark]
        ys = [p.y * h for p in lm.landmark]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        
        if area > best_area:
            best_area = area
            best_index = i

    return landmarks_list[best_index]


def compute_robot_joint_angles(skeleton, image_shape):
    h, w, _ = image_shape
    angles = []

    for (a, b, c) in SELECTED_JOINTS:
        p1 = [skeleton.landmark[a].x * w, skeleton.landmark[a].y * h, skeleton.landmark[a].z]
        p2 = [skeleton.landmark[b].x * w, skeleton.landmark[b].y * h, skeleton.landmark[b].z]
        p3 = [skeleton.landmark[c].x * w, skeleton.landmark[c].y * h, skeleton.landmark[c].z]

        angle = get_angle(p1, p2, p3)
        angles.append(angle)

    return np.array(angles)


def draw_skeleton(img, skeleton):
    mp_drawing.draw_landmarks(img, skeleton, mp_pose.POSE_CONNECTIONS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Input image file")
    parser.add_argument("--save", type=str, default="sk_out.png", help="Save skeleton image")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(" ERROR: Image not found")
        return
    
    h, w, _ = img.shape

    with mp_pose.Pose(static_image_mode=True, model_complexity=2) as pose:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if not results.pose_landmarks:
            print(" No person detected!")
            return

        # Select only the largest person in image
        skeleton = select_largest_person([results.pose_landmarks], img.shape)

        #  Draw skeleton
        draw_skeleton(img, skeleton)
        cv2.imwrite(args.save, img)
        print(f"Skeleton saved as {args.save}")

        #  Compute Pose vector θ_init
        theta_init = compute_robot_joint_angles(skeleton, img.shape)
        print("\n Initial Joint Angle Vector (θ_init):")
        print(theta_init)

        #  Save angles to npy
        np.save("theta_init.npy", theta_init)
        print(" Saved angles → theta_init.npy")


if __name__ == "__main__":
    main()
