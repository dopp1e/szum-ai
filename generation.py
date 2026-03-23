from pathlib import Path
import random
import cv2
from cv2.typing import MatLike
import os
import matplotlib.pyplot as plt
import numpy as np

seed = "SystemyZUczeniemMaszynowym"
seed_offset_card_pick = "CardPick"

bg_path = "./img/bg"
generated_dataset_path = "./img/dataset"
generated_metadata_path = "./img/metadata"

card_ids = [
    "10c",
    "10d",
    "10h",
    "10s",
    "2c",
    "2d",
    "2h",
    "2s",
    "3c",
    "3d",
    "3h",
    "3s",
    "4c",
    "4d",
    "4h",
    "4s",
    "5c",
    "5d",
    "5h",
    "5s",
    "6c",
    "6d",
    "6h",
    "6s",
    "7c",
    "7d",
    "7h",
    "7s",
    "8c",
    "8d",
    "8h",
    "8s",
    "9c",
    "9d",
    "9h",
    "9s",
    "Ac",
    "Ad",
    "Ah",
    "As",
    "Jc",
    "Jd",
    "Jh",
    "Js",
    "Kc",
    "Kd",
    "Kh",
    "Ks",
    "Qc",
    "Qd",
    "Qh",
    "Qs",
]

card_names = [
    "ten of clubs",
    "ten of diamonds",
    "ten of hearts",
    "ten of spades",
    "two of clubs",
    "two of diamonds",
    "two of hearts",
    "two of spades",
    "three of clubs",
    "three of diamonds",
    "three of hearts",
    "three of spades",
    "four of clubs",
    "four of diamonds",
    "four of hearts",
    "four of spades",
    "five of clubs",
    "five of diamonds",
    "five of hearts",
    "five of spades",
    "six of clubs",
    "six of diamonds",
    "six of hearts",
    "six of spades",
    "seven of clubs",
    "seven of diamonds",
    "seven of hearts",
    "seven of spades",
    "eight of clubs",
    "eight of diamonds",
    "eight of hearts",
    "eight of spades",
    "nine of clubs",
    "nine of diamonds",
    "nine of hearts",
    "nine of spades",
    "ace of clubs",
    "ace of diamonds",
    "ace of hearts",
    "ace of spades",
    "jack of clubs",
    "jack of diamonds",
    "jack of hearts",
    "jack of spades",
    "king of clubs",
    "king of diamonds",
    "king of hearts",
    "king of spades",
    "queen of clubs",
    "queen of diamonds",
    "queen of hearts",
    "queen of spades",
]

# list of list indices that map above variables to standard card order (2c, 2d, etc.)
cards_in_order = [
    card_ids.index("2c"),
    card_ids.index("2d"),
    card_ids.index("2h"),
    card_ids.index("2s"),
    card_ids.index("3c"),
    card_ids.index("3d"),
    card_ids.index("3h"),
    card_ids.index("3s"),
    card_ids.index("4c"),
    card_ids.index("4d"),
    card_ids.index("4h"),
    card_ids.index("4s"),
    card_ids.index("5c"),
    card_ids.index("5d"),
    card_ids.index("5h"),
    card_ids.index("5s"),
    card_ids.index("6c"),
    card_ids.index("6d"),
    card_ids.index("6h"),
    card_ids.index("6s"),
    card_ids.index("7c"),
    card_ids.index("7d"),
    card_ids.index("7h"),
    card_ids.index("7s"),
    card_ids.index("8c"),
    card_ids.index("8d"),
    card_ids.index("8h"),
    card_ids.index("8s"),
    card_ids.index("9c"),
    card_ids.index("9d"),
    card_ids.index("9h"),
    card_ids.index("9s"),
    card_ids.index("10c"),
    card_ids.index("10d"),
    card_ids.index("10h"),
    card_ids.index("10s"),
    card_ids.index("Jc"),
    card_ids.index("Jd"),
    card_ids.index("Jh"),
    card_ids.index("Js"),
    card_ids.index("Qc"),
    card_ids.index("Qd"),
    card_ids.index("Qh"),
    card_ids.index("Qs"),
    card_ids.index("Kc"),
    card_ids.index("Kd"),
    card_ids.index("Kh"),
    card_ids.index("Ks"),
    card_ids.index("Ac"),
    card_ids.index("Ad"),
    card_ids.index("Ah"),
    card_ids.index("As"),
]

card_sizes = [
    [57.0, 89.0],  # bridge
    [44.0, 64.0],  # miniature
    [63.5, 89.0],  # poker
    [61.0, 97.0],  # european
    [70.0, 120.0],  # tarot
]


def load_backgrounds():
    bgs: list[MatLike] = []
    path_o = Path(bg_path)

    for file in path_o.rglob("*"):
        img = cv2.imread(file.as_posix())
        if img is None:
            continue
        bgs.append(img)

    return bgs


# def load_cards:
#


def count_gen_cards():
    card_paths: list[list[str]] = []
    for p in card_names:
        cur: list[str] = []
        for e in os.listdir(f"./gpiosenka/train/{p}"):
            cur.append(f"./gpiosenka/train/{p}/{e}")
        for e in os.listdir(f"./gpiosenka/test/{p}"):
            cur.append(f"./gpiosenka/test/{p}/{e}")
        for e in os.listdir(f"./gpiosenka/valid/{p}"):
            cur.append(f"./gpiosenka/valid/{p}/{e}")
        card_paths.append(cur)
    return card_paths


def make_dirs(dir_path: str):
    dir_path_o = Path(dir_path)
    dir_path_o.mkdir(parents=True, exist_ok=True)


def plot_card_counts(card_paths: list[list[str]], file_name_prefix: str = ""):
    counts = [len(paths) for paths in card_paths]
    bar_width = 0.4
    spacing = 0.4
    indices = [i * (bar_width + spacing) for i in range(len(counts))]
    plt.figure(figsize=(max(12, len(counts) / 2.5), 6))
    bars = plt.bar(indices, counts, width=bar_width)
    plt.xticks(indices, [card_names[i] for i in cards_in_order], rotation=90)
    plt.xlabel("Card")
    plt.ylabel("Count")
    plt.title("Number of source card images available")
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    make_dirs(generated_metadata_path)
    plt.savefig(f"{generated_metadata_path}/{file_name_prefix}card_source_counts.png")


def normalize_card_amounts(card_paths: list[list[str]], count: int = -1):
    random.seed((seed + seed_offset_card_pick))
    if count == -1:
        count = min(len(paths) for paths in card_paths)
    for paths in card_paths:
        while len(paths) > count:
            remove_idx = random.randint(0, len(paths) - 1)
            _ = paths.pop(remove_idx)


def generate_card_image(card_paths: list[list[str]], backgrounds: list[MatLike]):
    out_size = 416
    min_card_frac = 0.10
    max_card_frac = 0.50
    bg_to_use = random.randint(0, len(backgrounds) - 1)
    bg_img = backgrounds[bg_to_use]
    bg_h, bg_w = bg_img.shape[:2]
    print(f"Background size: {bg_w}x{bg_h}")

    # Select a random 416x416 crop from the background
    if bg_w < out_size or bg_h < out_size:
        raise ValueError("Background too small for 416x416 crop")
    x0 = random.randint(0, bg_w - out_size)
    y0 = random.randint(0, bg_h - out_size)
    out_img = bg_img[y0 : y0 + out_size, x0 : x0 + out_size].copy()

    rectangles = []
    attempts = 0
    max_attempts = 1000
    while True:
        attempts += 1
        if attempts > max_attempts:
            print("Max attempts reached, breaking loop.")
            break

        which_card = random.randint(0, len(card_paths) - 1)
        if not card_paths[which_card]:
            print(f"Card set {which_card} is empty, skipping.")
            continue
        which_image = random.randint(0, len(card_paths[which_card]) - 1)
        card_img = cv2.imread(card_paths[which_card][which_image])
        if card_img is None:
            print(f"Failed to load card image: {card_paths[which_card][which_image]}")
            continue

        # Pick a random scale from card_sizes (desired size in mm)
        scale_w, scale_h = random.choice(card_sizes)
        px_per_mm = 11.81
        target_w = int(scale_w * px_per_mm)
        target_h = int(scale_h * px_per_mm)
        if target_w < 1 or target_h < 1:
            print("Target card size too small, skipping.")
            continue

        # Resize card to target size, keeping aspect ratio
        orig_h, orig_w = card_img.shape[:2]
        aspect = orig_w / orig_h
        if target_w / aspect <= target_h:
            new_w = target_w
            new_h = int(target_w / aspect)
        else:
            new_h = target_h
            new_w = int(target_h * aspect)

        # Further scale so that the largest dimension is between 10% and 50% of out_size
        largest_dim = max(new_w, new_h)
        min_dim = int(out_size * min_card_frac)
        max_dim = int(out_size * max_card_frac)
        if largest_dim > max_dim:
            scale = max_dim / largest_dim
            new_w = int(new_w * scale)
            new_h = int(new_h * scale)
        elif largest_dim < min_dim:
            scale = min_dim / largest_dim
            new_w = int(new_w * scale)
            new_h = int(new_h * scale)

        card_img = cv2.resize(card_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        card_h, card_w = card_img.shape[:2]

        # Create a white mask with rounded corners
        mask = np.zeros((card_h, card_w), dtype=np.uint8)
        radius = int(min(card_w, card_h) * 0.08)  # 8% of min dimension
        cv2.rectangle(mask, (radius, 0), (card_w - radius, card_h), 255, -1)
        cv2.rectangle(mask, (0, radius), (card_w, card_h - radius), 255, -1)
        cv2.circle(mask, (radius, radius), radius, 255, -1)
        cv2.circle(mask, (card_w - radius - 1, radius), radius, 255, -1)
        cv2.circle(mask, (radius, card_h - radius - 1), radius, 255, -1)
        cv2.circle(mask, (card_w - radius - 1, card_h - radius - 1), radius, 255, -1)

        # --- Rotation with bounding box ---
        rotation = random.uniform(-180, 180)
        center = (card_w / 2, card_h / 2)
        rot_mat = cv2.getRotationMatrix2D(center, rotation, 1.0)

        # Compute the size of the rotated image's bounding box
        corners = np.array(
            [[0, 0], [card_w, 0], [card_w, card_h], [0, card_h]], dtype=np.float32
        )
        ones = np.ones((4, 1), dtype=np.float32)
        corners_hom = np.hstack([corners, ones])
        rotated_corners = (rot_mat @ corners_hom.T).T
        min_x, min_y = rotated_corners.min(axis=0)
        max_x, max_y = rotated_corners.max(axis=0)
        rot_w = int(np.ceil(max_x - min_x))
        rot_h = int(np.ceil(max_y - min_y))

        # Adjust rotation matrix to shift the image so the whole card is visible
        rot_mat[0, 2] -= min_x
        rot_mat[1, 2] -= min_y

        # Rotate card onto a canvas big enough to hold it
        rotated_card = cv2.warpAffine(
            card_img,
            rot_mat,
            (rot_w, rot_h),
            flags=cv2.INTER_LINEAR,
            borderValue=(0, 0, 0),
        )

        # Now, randomly place this rotated card in the output image
        if out_size - rot_w <= 0 or out_size - rot_h <= 0:
            print("Rotated card does not fit in output image, skipping.")
            continue
        x_offset = int(random.uniform(0, out_size - rot_w))
        y_offset = int(random.uniform(0, out_size - rot_h))

        # Compute the translated corners in the output image
        translated_corners = rotated_corners - [min_x, min_y] + [x_offset, y_offset]

        # Rotate the mask using the same rotation matrix and bounding box
        rotated_mask = cv2.warpAffine(
            mask, rot_mat, (rot_w, rot_h), flags=cv2.INTER_NEAREST, borderValue=0
        )

        # Overlay the rotated card onto the output image without masking (copy all pixels)
        # out_img[y_offset : y_offset + rot_h, x_offset : x_offset + rot_w] = (
        #    rotated_card[:, :, :3]
        # )
        # Overlay using the mask (rounded corners)
        roi = out_img[y_offset : y_offset + rot_h, x_offset : x_offset + rot_w]
        mask3 = rotated_mask.astype(bool)
        for c in range(3):
            roi[:, :, c][mask3] = rotated_card[:, :, c][mask3]
        out_img[y_offset : y_offset + rot_h, x_offset : x_offset + rot_w] = roi

        # Randomly pick two corners and shuffle their order
        idxs = random.sample(range(4), 2)
        random.shuffle(idxs)
        (x1, y1), (x2, y2) = translated_corners[idxs[0]], translated_corners[idxs[1]]
        rectangles.append((float(x1), float(y1), float(x2), float(y2)))

        if len(rectangles) >= 1 and random.random() < 0.15:
            print(f"Stopping after {len(rectangles)} cards.")
            break

    return out_img, rectangles
