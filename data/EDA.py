import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = "dataset"

def count_fake(split_name):
    total_images = 0
    fake_dir = os.path.join(ROOT_DIR, split_name, "fake")

    for manipulation in os.listdir(fake_dir):
        manipulation_dir = os.path.join(fake_dir, manipulation)

        for video_id in os.listdir(manipulation_dir):
            video_dir = os.path.join(manipulation_dir, video_id)

            image_count = len(os.listdir(video_dir))

            if image_count != 5:
                print(video_dir)

            total_images += image_count

    return total_images


def count_real(split_name):
    total_images = 0
    real_dir = os.path.join(ROOT_DIR, split_name, "real")

    for video_id in os.listdir(real_dir):
        video_dir = os.path.join(real_dir, video_id)

        image_count = len(os.listdir(video_dir))

        if image_count != 5:
            print(video_dir)

        total_images += image_count

    return total_images


def get_dataset_statistics():
    split_names = ["train", "val", "test"]

    real_counts = [count_real(split) for split in split_names]
    fake_counts = [count_fake(split) for split in split_names]

    return real_counts, fake_counts

# =========================
# Visualization
# =========================

def plot_dataset_distribution(real_counts, fake_counts):
    splits = ["Train", "Validation", "Test"]

    x = np.arange(len(splits))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

    real_bars = ax.bar(
        x - width / 2,
        real_counts,
        width,
        label="Real",
        color="#2A9D8F",
        edgecolor="white",
        linewidth=1
    )

    fake_bars = ax.bar(
        x + width / 2,
        fake_counts,
        width,
        label="Fake",
        color="#E76F51",
        edgecolor="white",
        linewidth=1
    )

    ax.set_ylabel(
        "Số lượng Ảnh",
        fontsize=12,
        fontweight="bold",
        color="#333333"
    )

    ax.set_title(
        "Phân bố dữ liệu ảnh Real/Fake trên các tập Train, Val",
        fontsize=15,
        fontweight="bold",
        color="#111111",
        pad=20
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        splits,
        fontsize=12,
        fontweight="bold",
        color="#555555"
    )

    ax.legend(
        fontsize=11,
        loc="upper right",
        frameon=True,
        shadow=True
    )

    ax.bar_label(
        real_bars,
        padding=3,
        fmt="%d",
        fontsize=11,
        color="#2A9D8F",
        fontweight="bold"
    )

    ax.bar_label(
        fake_bars,
        padding=3,
        fmt="%d",
        fontsize=11,
        color="#E76F51",
        fontweight="bold"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.6,
        color="#BBBBBB"
    )

    ax.set_axisbelow(True)

    max_value = max(max(real_counts), max(fake_counts))
    ax.set_ylim(0, max_value * 1.2)

    fig.tight_layout()
    plt.show()



def get_train_ids():
    return set(
        os.listdir(
            os.path.join(ROOT_DIR, "train", "real")
        )
    )


def count_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    return frame_count


def get_video_duration(video_path):
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.release()

    return frame_count / fps if fps > 0 else 0



def collect_frame_counts():
    frame_counts = []
    train_ids = get_train_ids()

    original_dir = os.path.join(ROOT_DIR, "original")

    for video_file in os.listdir(original_dir):
        video_id = video_file.replace(".mp4", "")

        if video_id in train_ids:
            video_path = os.path.join(original_dir, video_file)
            frame_counts.append(count_frames(video_path))

    return frame_counts


def collect_video_durations():
    durations = []
    train_ids = get_train_ids()

    original_dir = os.path.join(ROOT_DIR, "original")

    for video_file in os.listdir(original_dir):
        video_id = video_file.replace(".mp4", "")

        if video_id in train_ids:
            video_path = os.path.join(original_dir, video_file)
            durations.append(get_video_duration(video_path))

    return durations

def plot_histogram(
    data,
    title,
    xlabel,
    color,
    bins=20
):
    plt.figure(figsize=(10, 6))

    plt.hist(
        data,
        bins=bins,
        color=color,
        edgecolor="white"
    )

    plt.title(
        title,
        fontsize=15,
        fontweight="bold",
        color="#111111"
    )

    plt.xlabel(
        xlabel,
        fontsize=12,
        fontweight="bold",
        color="#333333"
    )

    plt.ylabel(
        "Tần suất",
        fontsize=12,
        fontweight="bold",
        color="#333333"
    )

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.6,
        color="#BBBBBB"
    )

    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    real_counts, fake_counts = get_dataset_statistics()

    plot_dataset_distribution(
        real_counts,
        fake_counts
    )

    # frame_counts = collect_frame_counts()
    # plot_histogram(
    #     frame_counts,
    #     title="Phân bố số lượng khung hình",
    #     xlabel="Số lượng khung hình",
    #     color="#2A9D8F"
    # )

    # durations = collect_video_durations()
    # plot_histogram(
    #     durations,
    #     title="Phân bố thời lượng video",
    #     xlabel="Thời lượng (seconds)",
    #     color="#E76F51"
    # )