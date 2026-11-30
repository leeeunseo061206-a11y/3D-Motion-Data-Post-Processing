import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
import cv2
import mediapipe as mp
from scipy.signal import savgol_filter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")

os.makedirs(OUT_DIR, exist_ok=True)

# 비교 그래프 저장 여부 설정
SHOW_GRAPHS = True


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []
    visibility_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")

        pts = group[["x","y","z"]].values  # (33,3)
        visibility = group["visibility"].values

        pts_seq.append(pts)
        visibility_seq.append(visibility)

    return np.array(pts_seq), np.array(visibility_seq)   # 좌표 (T,33,3), visibility (T,33)


# 인식 신뢰도가 낮은 팔과 손 관절 보정
def correct_arm_tracking(seq, visibility):

    seq = seq.copy()

    frames = np.arange(len(seq))

    visibility_threshold = 0.5

    # 양쪽 어깨, 팔꿈치, 손목, 손 관절
    arm_landmarks = [
        11, 12,
        13, 14,
        15, 16,
        17, 18,
        19, 20,
        21, 22
    ]

    for landmark in arm_landmarks:

        valid = (
            (visibility[:, landmark] >= visibility_threshold)
            & np.all(
                np.isfinite(seq[:, landmark, :]),
                axis=1
            )
        )

        if np.sum(valid) < 2:
            continue

        # 정상적으로 인식된 프레임 사이의 짧은 오류만 보정
        valid_frames = frames[valid]

        for start, end in zip(
            valid_frames[:-1],
            valid_frames[1:]
        ):

            if 1 < end - start <= 6:

                for axis in range(3):

                    seq[start:end + 1, landmark, axis] = np.interp(
                        frames[start:end + 1],
                        [start, end],
                        [
                            seq[start, landmark, axis],
                            seq[end, landmark, axis]
                        ]
                    )

    return seq


def smooth_motion(seq):
    # 관절 움직임 스무딩
    if len(seq) < 5:
        return seq.copy()

    smoothed_seq = savgol_filter(
        seq,
        window_length=5,
        polyorder=2,
        axis=0
    )

    return smoothed_seq


# 원본 영상에서 골반의 좌우 이동량 추출
def extract_root_motion(video_path):

    cap = cv2.VideoCapture(video_path)
    mp_pose = mp.solutions.pose

    hip_positions = []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.7
    ) as pose:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            if results.pose_landmarks:

                landmarks = results.pose_landmarks.landmark

                left_hip = landmarks[23].x
                right_hip = landmarks[24].x

                hip_x = (left_hip + right_hip) / 2

                hip_positions.append(hip_x)

            else:
                hip_positions.append(np.nan)

    cap.release()

    hip_positions = np.array(hip_positions)

    valid = np.isfinite(hip_positions)

    if np.sum(valid) < 2:
        return None

    frames = np.arange(len(hip_positions))

    hip_positions = np.interp(
        frames,
        frames[valid],
        hip_positions[valid]
    )

    hip_positions = smooth_motion(hip_positions)

    root_x = hip_positions - hip_positions[0]

    return root_x


# 관절 데이터에 좌우 이동량 적용
def apply_root_motion(seq, root_x):

    seq = seq.copy()

    if root_x is None:
        print("Root motion extraction failed.")
        return seq

    if len(root_x) != len(seq):
        print("Frame count mismatch.")
        return seq

    movement_scale = 2.0

    seq[:, :, 0] += root_x[:, None] * movement_scale

    print("Root motion applied.")

    return seq


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def create_fixed_ground_target(raw_seq):

    seq = raw_seq.copy()

    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 양쪽 발뒤꿈치와 발끝의 높이 추출
    foot_y = seq[:, [
        LEFT_HEEL,
        RIGHT_HEEL,
        LEFT_FOOT,
        RIGHT_FOOT
    ], 1]

    # 프레임마다 가장 낮은 발의 위치 계산
    frame_ground = np.min(foot_y, axis=1)

    # 몸 전체의 높이를 바닥에 맞게 보정
    seq[:, :, 1] -= frame_ground[:, None]

    return seq


# 후처리 전후 관절 데이터 비교 그래프
def plot_motion_comparison(corrected_seq, smoothed_seq, moved_seq):

    import matplotlib.pyplot as plt

    frames = np.arange(len(corrected_seq))

    # ---------------------------------------
    # 1) Motion Smoothing 비교
    # ---------------------------------------

    RIGHT_WRIST = 16

    plt.figure(figsize=(10, 4))

    plt.plot(
        frames,
        corrected_seq[:, RIGHT_WRIST, 1],
        label="Before Smoothing",
        color="gray",
        alpha=0.7
    )

    plt.plot(
        frames,
        smoothed_seq[:, RIGHT_WRIST, 1],
        label="After Smoothing",
        color="royalblue"
    )

    plt.title("Motion Smoothing - Right Wrist")
    plt.xlabel("Frame")
    plt.ylabel("Y Position")
    plt.legend()
    plt.grid(alpha=0.3)

    # 특정 프레임 구간 확대
    plt.xlim(100, 400)

    plt.tight_layout()

    # 움직임 스무딩 비교 그래프 저장
    plt.savefig(
        os.path.join(OUT_DIR, "motion_smoothing.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ---------------------------------------
    # 2) Root Motion 비교
    # ---------------------------------------

    LEFT_HIP = 23
    RIGHT_HIP = 24

    before_root = (
        smoothed_seq[:, LEFT_HIP, 0]
        + smoothed_seq[:, RIGHT_HIP, 0]
    ) / 2

    after_root = (
        moved_seq[:, LEFT_HIP, 0]
        + moved_seq[:, RIGHT_HIP, 0]
    ) / 2

    plt.figure(figsize=(10, 4))

    plt.plot(
        frames,
        before_root,
        label="Before Root Motion",
        color="gray",
        alpha=0.7
    )

    plt.plot(
        frames,
        after_root,
        label="After Root Motion",
        color="royalblue"
    )

    plt.title("Root Motion - Hip Center")
    plt.xlabel("Frame")
    plt.ylabel("X Position")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # 좌우 이동 보정 비교 그래프 저장
    plt.savefig(
        os.path.join(OUT_DIR, "root_motion.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = [
        os.path.join(
            RAW_KEYPOINTS_DIR,
            "[TXT_연준]_진짜_쩔어준_연준_스모크_챌린지.npz"
        )
    ]

    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq, visibility = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # Arm Tracking Correction
        # ---------------------------------------
        corrected_seq = correct_arm_tracking(
            raw_seq,
            visibility
        )

        # ---------------------------------------
        # Motion Smoothing
        # ---------------------------------------
        smoothed_seq = smooth_motion(corrected_seq)

        # ---------------------------------------
        # Root Motion
        # ---------------------------------------
        video_path = os.path.join(
            RAW_VIDEO_DIR,
            f"{base}.mp4"
        )

        root_x = extract_root_motion(video_path)

        moved_seq = apply_root_motion(smoothed_seq, root_x)

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_fixed_ground_target(moved_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)
        
        # 후처리 전후 비교 그래프 표시
        if SHOW_GRAPHS:
            plot_motion_comparison(
                corrected_seq,
                smoothed_seq,
                moved_seq
            )

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=35)
    raw = np.load(f"./data/processed/[TXT_연준]_진짜_쩔어준_연준_스모크_챌린지_target.npy")
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()