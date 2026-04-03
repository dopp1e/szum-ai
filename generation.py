from pathlib import Path
import random
import cv2
from cv2.typing import MatLike
import os
import json
import shutil
from typing import Any, TypedDict
import matplotlib.pyplot as plt
import numpy as np
from progress.bar import Bar

image_width = 416.0
image_height = 416.0

seed = "SystemyZUczeniemMaszynowym"
seed_offset_card_pick = "CardPick"

bg_path = "./img/bg"
generated_dataset_path = "./img/dataset"
generated_metadata_path = "./img/metadata"
manual_allowlist_default_path = "./manual_allowlist.txt"
legacy_manual_allowlist_path = "./img/metadata/manual_allowlist.txt"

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

source_split_paths = ["train", "test", "valid"]

# corner rois for symbol cluster extraction (fractions of card width/height)
corner_scan_frac = {
    "x": 0.34,
    "y": 0.29,
}

# fallback fixed corner roi when contour extraction fails
corner_fallback_frac = {
    "x1": 0.03,
    "y1": 0.03,
    "x2": 0.28,
    "y2": 0.24,
}

strict_quality_thresholds = {
    "min_w": 80,
    "min_h": 120,
    "min_laplacian": 40.0,
    "min_std": 20.0,
    "min_edge_ratio": 0.012,
    "max_edge_ratio": 0.33,
    "min_fg_ratio": 0.01,
    "max_fg_ratio": 0.35,
}


class SourceCacheEntry(TypedDict):
    path: str
    corners_norm: dict[str, tuple[float, float, float, float]]


class LabelCandidate(TypedDict):
    bbox: tuple[float, float, float, float]
    corner_mask: MatLike


class PlacementRecord(TypedDict):
    card_idx: int
    image_idx: int
    card_mask: MatLike
    labels: list[LabelCandidate]


class ImageData:
    card_ids: list[int]
    rectangles: list[tuple[float, float, float, float]]

    def __init__(
        self, card_ids: list[int], rectangles: list[tuple[float, float, float, float]]
    ):
        self.card_ids = card_ids
        self.rectangles = rectangles


def load_backgrounds():
    bgs: list[MatLike] = []
    path_o = Path(bg_path)

    for file in path_o.rglob("*"):
        img = cv2.imread(file.as_posix())
        if img is None:
            continue
        bgs.append(img)

    return bgs


def _iter_source_card_files(card_name: str):
    paths: list[str] = []
    for split in source_split_paths:
        split_dir = Path(f"./gpiosenka/{split}/{card_name}")
        if not split_dir.is_dir():
            continue
        for item in split_dir.iterdir():
            if item.is_file():
                paths.append(item.as_posix())
    return paths


def _corner_rois(width: int, height: int):
    roi_w = max(8, int(width * corner_scan_frac["x"]))
    roi_h = max(8, int(height * corner_scan_frac["y"]))
    return {
        "tl": (0, 0, roi_w, roi_h),
        "br": (width - roi_w, height - roi_h, width, height),
    }


def _corner_rois_all(width: int, height: int):
    roi_w = max(8, int(width * corner_scan_frac["x"]))
    roi_h = max(8, int(height * corner_scan_frac["y"]))
    return {
        "tl": (0, 0, roi_w, roi_h),
        "tr": (width - roi_w, 0, width, roi_h),
        "br": (width - roi_w, height - roi_h, width, height),
        "bl": (0, height - roi_h, roi_w, height),
    }


def _quality_metrics_for_patch(gray_patch: MatLike):
    if gray_patch.size == 0:
        return {
            "lap": 0.0,
            "std": 0.0,
            "edge_ratio": 0.0,
            "fg_ratio": 0.0,
        }

    # laplacian variance: quick blur proxy, low means patch is likely blurry.
    lap = float(cv2.Laplacian(gray_patch, cv2.CV_64F).var())
    # std dev: rough local contrast estimate.
    std = float(np.std(gray_patch))

    # canny density: how many edge pixels we get in this roi.
    edges = cv2.Canny(gray_patch, 60, 180)
    edge_ratio = float(np.count_nonzero(edges) / edges.size)

    # otsu + binary-inv gives a crude foreground mask for rank/suit ink.
    _, th = cv2.threshold(gray_patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # foreground ratio helps catch missing symbols or overly noisy patches.
    fg_ratio = float(np.count_nonzero(th) / th.size)
    return {
        "lap": lap,
        "std": std,
        "edge_ratio": edge_ratio,
        "fg_ratio": fg_ratio,
    }


def evaluate_card_image_quality(card_img: MatLike):
    h, w = card_img.shape[:2]
    reasons: list[str] = []
    if w < strict_quality_thresholds["min_w"] or h < strict_quality_thresholds["min_h"]:
        reasons.append("too_small")

    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
    rois = _corner_rois(w, h)
    patch_stats: dict[str, dict[str, float]] = {}

    for corner_name, (x1, y1, x2, y2) in rois.items():
        patch = gray[y1:y2, x1:x2]
        stats = _quality_metrics_for_patch(patch)
        patch_stats[corner_name] = stats

        if stats["lap"] < strict_quality_thresholds["min_laplacian"]:
            reasons.append(f"{corner_name}_blur")
        if stats["std"] < strict_quality_thresholds["min_std"]:
            reasons.append(f"{corner_name}_low_contrast")
        if stats["edge_ratio"] < strict_quality_thresholds["min_edge_ratio"]:
            reasons.append(f"{corner_name}_weak_edges")
        if stats["edge_ratio"] > strict_quality_thresholds["max_edge_ratio"]:
            reasons.append(f"{corner_name}_too_noisy")
        if stats["fg_ratio"] < strict_quality_thresholds["min_fg_ratio"]:
            reasons.append(f"{corner_name}_missing_fg")
        if stats["fg_ratio"] > strict_quality_thresholds["max_fg_ratio"]:
            reasons.append(f"{corner_name}_messy_fg")

    accepted = len(reasons) == 0
    return accepted, patch_stats, reasons


def filter_card_paths_strict(card_paths: list[list[str]], file_name_prefix: str = ""):
    filtered: list[list[str]] = []
    summary: list[dict[str, Any]] = []

    for class_idx, paths in enumerate(card_paths):
        class_accepted: list[str] = []
        class_reject_reasons: dict[str, int] = {}
        for path in paths:
            card_img = cv2.imread(path)
            if card_img is None:
                class_reject_reasons["load_failed"] = (
                    class_reject_reasons.get("load_failed", 0) + 1
                )
                continue

            accepted, _, reasons = evaluate_card_image_quality(card_img)
            if accepted:
                class_accepted.append(path)
                continue

            for reason in reasons:
                class_reject_reasons[reason] = class_reject_reasons.get(reason, 0) + 1

        filtered.append(class_accepted)
        summary.append(
            {
                "card_idx": class_idx,
                "card_name": card_names[class_idx],
                "before": len(paths),
                "after": len(class_accepted),
                "reasons": class_reject_reasons,
            }
        )

    make_dirs(generated_metadata_path)
    report_path = (
        Path(generated_metadata_path) / f"{file_name_prefix}strict_filter_report.json"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return filtered, summary


def _canonical_source_path(path: str):
    return Path(path).resolve().as_posix()


def _normalize_allowlist_token(path: str):
    token = path.strip().replace("\\", "/")
    while token.startswith("./"):
        token = token[2:]
    return token


def _preferred_allowlist_entry(path: str):
    rel = Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    if rel.startswith("gpiosenka/"):
        return rel[len("gpiosenka/") :]
    return rel


def _path_aliases(path: str):
    aliases: set[str] = set()

    # Keep raw and normalized entry forms
    raw = _normalize_allowlist_token(path)
    if raw:
        aliases.add(raw)

    # Absolute and workspace-relative forms
    resolved = Path(path).resolve()
    aliases.add(_normalize_allowlist_token(resolved.as_posix()))
    try:
        rel = resolved.relative_to(Path.cwd().resolve()).as_posix()
        aliases.add(_normalize_allowlist_token(rel))
        if rel.startswith("gpiosenka/"):
            aliases.add(_normalize_allowlist_token(rel[len("gpiosenka/") :]))
    except ValueError:
        pass

    # If user provides a path that skips gpiosenka, add prefixed variants.
    split_prefixes = tuple(f"{split}/" for split in source_split_paths)
    if raw.startswith(split_prefixes):
        aliases.add(_normalize_allowlist_token(f"gpiosenka/{raw}"))
        aliases.add(
            _normalize_allowlist_token(Path(f"gpiosenka/{raw}").resolve().as_posix())
        )

    return aliases


def _corner_mode_config(corner_mode: str):
    # small helper to keep corner mode logic in one place.
    if corner_mode == "opposite":
        return ["tl", "br"], True
    if corner_mode == "all":
        return ["tl", "tr", "br", "bl"], True
    return None, False


def _normalized_to_box(
    norm_box: tuple[float, float, float, float], width: int, height: int
):
    x1, y1, x2, y2 = norm_box
    return (
        int(round(x1 * width)),
        int(round(y1 * height)),
        int(round(x2 * width)),
        int(round(y2 * height)),
    )


def _box_to_normalized(box: tuple[int, int, int, int], width: int, height: int):
    x1, y1, x2, y2 = box
    if width <= 0 or height <= 0:
        return None
    return (
        float(x1 / width),
        float(y1 / height),
        float(x2 / width),
        float(y2 / height),
    )


def build_source_corner_cache(
    card_paths: list[list[str]],
    corner_mode: str = "opposite",
):
    # precompute corner bboxes once so generation only applies transforms later.
    cache: list[list[SourceCacheEntry]] = []
    corners_to_try, allow_fallback = _corner_mode_config(corner_mode)

    for class_paths in card_paths:
        class_cache: list[SourceCacheEntry] = []
        for path in class_paths:
            img = cv2.imread(path)
            if img is None:
                continue

            h, w = img.shape[:2]
            if corners_to_try is None:
                selected = _adaptive_corner_names(img)
                selected_allow_fallback = False
            else:
                selected = corners_to_try
                selected_allow_fallback = allow_fallback

            corners_norm: dict[str, tuple[float, float, float, float]] = {}
            for corner_name in selected:
                box = _extract_corner_box(
                    img,
                    corner_name,
                    allow_fallback=selected_allow_fallback,
                )
                if box is None:
                    continue
                normalized = _box_to_normalized(box, w, h)
                if normalized is None:
                    continue
                corners_norm[corner_name] = normalized

            if not corners_norm:
                continue

            class_cache.append(
                {
                    "path": path,
                    "corners_norm": corners_norm,
                }
            )
        cache.append(class_cache)

    return cache


def write_manual_allowlist_template(card_paths: list[list[str]], allowlist_path: str):
    make_dirs(Path(allowlist_path).parent.as_posix())
    with open(allowlist_path, "w", encoding="utf-8") as f:
        f.write("# manual allowlist for card source images\n")
        f.write("# keep only files you have reviewed and approved:\n")
        f.write("# - uncomment approved file paths\n")
        f.write("# - use relative path in the dir, e.g. 'train/ten of clubs/001.jpg'\n")
        f.write("# - keep unapproved paths commented out\n")
        f.write("# - empty lines and # comments are ignored\n\n")
        for class_idx, paths in enumerate(card_paths):
            f.write(f"# {card_names[class_idx]}\n")
            for path in paths:
                f.write(f"# {_preferred_allowlist_entry(path)}\n")
            f.write("\n")


def load_manual_allowlist(allowlist_path: str):
    allowlist_file = Path(allowlist_path)
    if (
        allowlist_file.resolve() == Path(manual_allowlist_default_path).resolve()
        and not allowlist_file.is_file()
    ):
        legacy_file = Path(legacy_manual_allowlist_path)
        if legacy_file.is_file():
            shutil.copyfile(legacy_file.as_posix(), allowlist_file.as_posix())

    if not allowlist_file.is_file():
        return None

    approved: set[str] = set()
    with open(allowlist_file, "r", encoding="utf-8") as f:
        for line in f:
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            approved.update(_path_aliases(entry))
    return approved


def filter_card_paths_manual_allowlist(
    card_paths: list[list[str]],
    allowlist_path: str,
    file_name_prefix: str = "",
):
    approved = load_manual_allowlist(allowlist_path)
    if approved is None:
        write_manual_allowlist_template(card_paths, allowlist_path)
        approved = set()

    filtered: list[list[str]] = []
    summary: list[dict[str, Any]] = []
    for class_idx, paths in enumerate(card_paths):
        class_filtered: list[str] = []
        for path in paths:
            path_keys = _path_aliases(path)
            if path_keys.intersection(approved):
                class_filtered.append(path)

        filtered.append(class_filtered)
        summary.append(
            {
                "card_idx": class_idx,
                "card_name": card_names[class_idx],
                "before": len(paths),
                "after": len(class_filtered),
            }
        )

    make_dirs(generated_metadata_path)
    report_path = (
        Path(generated_metadata_path)
        / f"{file_name_prefix}manual_allowlist_report.json"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "allowlist_path": Path(allowlist_path).resolve().as_posix(),
                "approved_count": len(approved),
                "per_class": summary,
            },
            f,
            indent=2,
        )

    return filtered, summary


def count_gen_cards():
    card_paths: list[list[str]] = []
    for p in card_names:
        card_paths.append(_iter_source_card_files(p))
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


def image_data_to_string(
    chosen_cards: list[int],
    chosen_images: list[int],
    rectangles: list[tuple[float, float, float, float]],
    background: int,
    card_type: int,
):
    s = ""

    if len(chosen_cards) != len(rectangles):
        print("couldn't save image data to string")
        return s

    for i in range(len(chosen_cards)):
        card_idx = chosen_cards[i]
        x1, y1, x2, y2 = rectangles[i]
        # convert to yolov5 pytorch txt (per: https://roboflow.com/formats/yolov5-pytorch-txt)
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        s += f"{card_idx} {center_x / image_width:.5f} {center_y / image_height:.5f} {width / image_width:.5f} {height / image_height:.5f}\n"

    s += "\n\n"

    for i in range(len(chosen_images)):
        s += f"{chosen_images[i]} "

    s += f"\n{background}\n{card_type}\n"

    return s


def string_to_image_data(s: str):
    parts = s.split("\n\n")

    chosen_cards: list[int] = []
    rectangles: list[tuple[float, float, float, float]] = []
    if len(parts) >= 1:
        lines = parts[0].strip().split("\n")
        for line in lines:
            line_parts = line.split(" ")
            chosen_card = line_parts[0]
            center_x = line_parts[1]
            center_y = line_parts[2]
            width = line_parts[3]
            height = line_parts[4]

            chosen_cards.append(int(chosen_card))
            rectangles.append(
                (
                    float(center_x) * image_width - float(width) * image_width / 2,
                    float(center_y) * image_height - float(height) * image_height / 2,
                    float(center_x) * image_width + float(width) * image_width / 2,
                    float(center_y) * image_height + float(height) * image_height / 2,
                )
            )

    return chosen_cards, rectangles


def _fallback_corner_box(card_w: int, card_h: int, corner: str):
    x1 = int(card_w * corner_fallback_frac["x1"])
    y1 = int(card_h * corner_fallback_frac["y1"])
    x2 = int(card_w * corner_fallback_frac["x2"])
    y2 = int(card_h * corner_fallback_frac["y2"])

    if corner == "br":
        return (card_w - x2, card_h - y2, card_w - x1, card_h - y1)
    if corner == "tr":
        return (card_w - x2, y1, card_w - x1, y2)
    if corner == "bl":
        return (x1, card_h - y2, x2, card_h - y1)
    return (x1, y1, x2, y2)


def _extract_corner_box(card_img: MatLike, corner: str, allow_fallback: bool = True):
    card_h, card_w = card_img.shape[:2]
    rois = _corner_rois_all(card_w, card_h)
    rx1, ry1, rx2, ry2 = rois[corner]

    roi = card_img[ry1:ry2, rx1:rx2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((2, 2), dtype=np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = max(1, th.shape[0] * th.shape[1])
    min_area = roi_area * 0.002
    max_area = roi_area * 0.60

    xs: list[int] = []
    ys: list[int] = []
    xe: list[int] = []
    ye: list[int] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w <= 1 or h <= 1:
            continue
        xs.append(x)
        ys.append(y)
        xe.append(x + w)
        ye.append(y + h)

    if not xs:
        if allow_fallback:
            return _fallback_corner_box(card_w, card_h, corner)
        return None

    pad = 2
    x1 = max(0, min(xs) - pad)
    y1 = max(0, min(ys) - pad)
    x2 = min(rx2 - rx1, max(xe) + pad)
    y2 = min(ry2 - ry1, max(ye) + pad)
    if x2 <= x1 or y2 <= y1:
        if allow_fallback:
            return _fallback_corner_box(card_w, card_h, corner)
        return None

    return (rx1 + x1, ry1 + y1, rx1 + x2, ry1 + y2)


def _adaptive_corner_names(card_img: MatLike):
    card_h, card_w = card_img.shape[:2]
    rois = _corner_rois_all(card_w, card_h)
    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
    chosen: list[str] = []

    for corner_name, (x1, y1, x2, y2) in rois.items():
        patch = gray[y1:y2, x1:x2]
        stats = _quality_metrics_for_patch(patch)
        if stats["fg_ratio"] < 0.015:
            continue
        if stats["edge_ratio"] < 0.008:
            continue
        if stats["std"] < 12.0:
            continue
        chosen.append(corner_name)
    return chosen


def _transform_points(rot_mat: MatLike, points: MatLike):
    points_h = np.hstack(
        [points.astype(np.float32), np.ones((points.shape[0], 1), dtype=np.float32)]
    )
    return (rot_mat @ points_h.T).T


def _extract_label_lines(details: str):
    section = details.split("\n\n")[0].strip()
    if not section:
        return []
    return [line.strip() for line in section.split("\n") if line.strip()]


def _save_filter_summary_plot(
    summary: list[dict[str, Any]], file_name_prefix: str = ""
):
    before = [int(item["before"]) for item in summary]
    after = [int(item["after"]) for item in summary]

    x = np.arange(len(summary))
    width = 0.4
    plt.figure(figsize=(max(12, len(summary) / 2.5), 6))
    plt.bar(x - width / 2, before, width=width, label="before")
    plt.bar(x + width / 2, after, width=width, label="after")
    plt.xticks(x, [card_names[i] for i in cards_in_order], rotation=90)
    plt.ylabel("Count")
    plt.title("Strict source filtering effect")
    plt.legend()
    plt.tight_layout()
    make_dirs(generated_metadata_path)
    plt.savefig(f"{generated_metadata_path}/{file_name_prefix}strict_filter_counts.png")


def generate_card_image(
    card_paths: list[list[str]],
    backgrounds: list[MatLike],
    min_visibility: float = 0.7,
    corner_mode: str = "opposite",
    source_corner_cache: list[list[SourceCacheEntry]] | None = None,
):
    out_size = 416
    min_card_frac = 0.10
    max_card_frac = 0.50
    bg_to_use = random.randint(0, len(backgrounds) - 1)
    bg_img = backgrounds[bg_to_use]
    bg_h, bg_w = bg_img.shape[:2]
    # Select a random 416x416 crop from the background
    if bg_w < out_size or bg_h < out_size:
        raise ValueError("Background too small for 416x416 crop")
    x0 = random.randint(0, bg_w - out_size)
    y0 = random.randint(0, bg_h - out_size)
    out_img = bg_img[y0 : y0 + out_size, x0 : x0 + out_size].copy()

    placements: list[PlacementRecord] = []
    attempts = 0
    max_attempts = 1000

    # Pick a random card size (aspect ratio) for all cards in this image
    card_type = random.randint(0, len(card_sizes) - 1)
    scale_w, scale_h = card_sizes[card_type]
    px_per_mm = 11.81
    target_w = int(scale_w * px_per_mm)
    target_h = int(scale_h * px_per_mm)

    while True:
        attempts += 1
        if attempts > max_attempts:
            break

        which_card = random.randint(0, len(card_paths) - 1)
        source_entry: SourceCacheEntry | None = None
        if source_corner_cache is not None:
            class_sources = source_corner_cache[which_card]
            if not class_sources:
                continue
            which_image = random.randint(0, len(class_sources) - 1)
            source_entry = class_sources[which_image]
            card_img = cv2.imread(source_entry["path"])
        else:
            if not card_paths[which_card]:
                continue
            which_image = random.randint(0, len(card_paths[which_card]) - 1)
            card_img = cv2.imread(card_paths[which_card][which_image])

        if card_img is None:
            continue

        # Stretch card to the chosen aspect ratio and size
        if target_w < 1 or target_h < 1:
            continue

        card_img = cv2.resize(
            card_img, (target_w, target_h), interpolation=cv2.INTER_AREA
        )
        card_h, card_w = card_img.shape[:2]

        # Further scale so that the largest dimension is between 10% and 50% of out_size
        largest_dim = max(card_w, card_h)
        min_dim = int(out_size * min_card_frac)
        max_dim = int(out_size * max_card_frac)
        if largest_dim > max_dim:
            scale = max_dim / largest_dim
            new_w = int(card_w * scale)
            new_h = int(card_h * scale)
            card_img = cv2.resize(
                card_img, (new_w, new_h), interpolation=cv2.INTER_AREA
            )
            card_w, card_h = new_w, new_h
        elif largest_dim < min_dim:
            scale = min_dim / largest_dim
            new_w = int(card_w * scale)
            new_h = int(card_h * scale)
            card_img = cv2.resize(
                card_img, (new_w, new_h), interpolation=cv2.INTER_AREA
            )
            card_w, card_h = new_w, new_h

        # Create a mask with rounded corners to avoid hard rectangle edges
        mask = np.zeros((card_h, card_w), dtype=np.uint8)
        radius = int(min(card_w, card_h) * 0.08)  # 8% of min dimension
        cv2.rectangle(mask, (radius, 0), (card_w - radius, card_h), 255, -1)
        cv2.rectangle(mask, (0, radius), (card_w, card_h - radius), 255, -1)
        cv2.circle(mask, (radius, radius), radius, 255, -1)
        cv2.circle(mask, (card_w - radius - 1, radius), radius, 255, -1)
        cv2.circle(mask, (radius, card_h - radius - 1), radius, 255, -1)
        cv2.circle(mask, (card_w - radius - 1, card_h - radius - 1), radius, 255, -1)

        # Rotation with bounding box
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

        # Randomly place this rotated card in the output image
        if out_size - rot_w <= 0 or out_size - rot_h <= 0:
            continue
        x_offset = int(random.uniform(0, out_size - rot_w))
        y_offset = int(random.uniform(0, out_size - rot_h))

        # Rotate the mask using the same rotation matrix and bounding box
        rotated_mask = cv2.warpAffine(
            mask, rot_mat, (rot_w, rot_h), flags=cv2.INTER_NEAREST, borderValue=0
        )

        # Overlay using the mask (rounded corners)
        roi = out_img[y_offset : y_offset + rot_h, x_offset : x_offset + rot_w]
        mask3 = rotated_mask.astype(bool)
        for c in range(3):
            roi[:, :, c][mask3] = rotated_card[:, :, c][mask3]
        out_img[y_offset : y_offset + rot_h, x_offset : x_offset + rot_w] = roi

        full_card_mask = np.zeros((out_size, out_size), dtype=np.uint8)
        full_card_mask[y_offset : y_offset + rot_h, x_offset : x_offset + rot_w] = (
            rotated_mask
        )

        # pick corner bboxes from cache when available, otherwise extract on the fly.
        if source_entry is not None:
            corners_norm = source_entry["corners_norm"]
            corners_to_try = list(corners_norm.keys())
            allow_fallback = False
        elif corner_mode == "opposite":
            corners_to_try = ["tl", "br"]
            allow_fallback = True
            corners_norm = None
        elif corner_mode == "all":
            corners_to_try = ["tl", "tr", "br", "bl"]
            allow_fallback = True
            corners_norm = None
        else:
            corners_to_try = _adaptive_corner_names(card_img)
            allow_fallback = False
            corners_norm = None

        label_candidates: list[LabelCandidate] = []
        for selected_corner in corners_to_try:
            if corners_norm is not None and selected_corner in corners_norm:
                cb_x1, cb_y1, cb_x2, cb_y2 = _normalized_to_box(
                    corners_norm[selected_corner],
                    card_w,
                    card_h,
                )
            else:
                corner_box = _extract_corner_box(
                    card_img,
                    selected_corner,
                    allow_fallback=allow_fallback,
                )
                if corner_box is None:
                    continue
                cb_x1, cb_y1, cb_x2, cb_y2 = corner_box

            corner_pts = np.array(
                [[cb_x1, cb_y1], [cb_x2, cb_y1], [cb_x2, cb_y2], [cb_x1, cb_y2]],
                dtype=np.float32,
            )
            rotated_corner_pts = _transform_points(rot_mat, corner_pts)
            translated_corner_pts = rotated_corner_pts + np.array(
                [x_offset, y_offset], dtype=np.float32
            )
            box_min = translated_corner_pts.min(axis=0)
            box_max = translated_corner_pts.max(axis=0)

            corner_mask = np.zeros((out_size, out_size), dtype=np.uint8)
            corner_poly = np.round(translated_corner_pts).astype(np.int32)
            cv2.fillConvexPoly(corner_mask, corner_poly, 255)
            corner_mask = cv2.bitwise_and(corner_mask, full_card_mask)
            corner_pixels = int(np.count_nonzero(corner_mask))
            if corner_pixels == 0:
                continue

            label_candidates.append(
                {
                    "bbox": (
                        float(box_min[0]),
                        float(box_min[1]),
                        float(box_max[0]),
                        float(box_max[1]),
                    ),
                    "corner_mask": corner_mask.astype(bool),
                }
            )

        if not label_candidates:
            continue

        placements.append(
            {
                "card_idx": which_card,
                "image_idx": which_image,
                "card_mask": full_card_mask.astype(bool),
                "labels": label_candidates,
            }
        )

        if len(placements) >= 1 and random.random() < 0.15:
            break

    covered_by_later = np.zeros((out_size, out_size), dtype=bool)
    cards: list[int] = []
    card_images: list[int] = []
    rectangles: list[tuple[float, float, float, float]] = []
    for idx in range(len(placements) - 1, -1, -1):
        record = placements[idx]
        for candidate in record["labels"]:
            corner_mask = candidate["corner_mask"]
            visible_corner = np.logical_and(
                corner_mask, np.logical_not(covered_by_later)
            )
            denom = float(np.count_nonzero(corner_mask))
            visible_ratio = (
                0.0 if denom == 0 else float(np.count_nonzero(visible_corner) / denom)
            )
            if visible_ratio < min_visibility:
                continue

            x1, y1, x2, y2 = candidate["bbox"]
            x1 = max(0.0, min(float(out_size - 1), x1))
            y1 = max(0.0, min(float(out_size - 1), y1))
            x2 = max(0.0, min(float(out_size - 1), x2))
            y2 = max(0.0, min(float(out_size - 1), y2))
            if x2 <= x1 or y2 <= y1:
                continue

            cards.append(int(record["card_idx"]))
            card_images.append(int(record["image_idx"]))
            rectangles.append((x1, y1, x2, y2))

        covered_by_later = np.logical_or(covered_by_later, record["card_mask"])

    details = image_data_to_string(cards, card_images, rectangles, bg_to_use, card_type)

    return out_img, details


def generate_dataset(
    card_paths: list[list[str]],
    backgrounds: list[MatLike],
    image_count: int,
    file_name_prefix: str = "",
    save_overlays: bool = True,
    min_visibility: float = 0.7,
    corner_mode: str = "opposite",
):
    make_dirs(generated_dataset_path)
    make_dirs(generated_metadata_path)

    # precompute corner bboxes once per source image; then reuse via transforms.
    source_corner_cache = build_source_corner_cache(card_paths, corner_mode=corner_mode)

    # if strict filters are too tight, some classes can become empty after cache build.
    if any(len(items) == 0 for items in source_corner_cache):
        raise ValueError(
            "At least one class has no usable cached corner boxes after preprocessing."
        )

    generated = 0
    with Bar('Generating', suffix='%(percent).1f%% - %(eta)ds', max=image_count) as bar:
        for i in range(image_count):
            img, details = generate_card_image(
                card_paths,
                backgrounds,
                min_visibility=min_visibility,
                corner_mode=corner_mode,
                source_corner_cache=source_corner_cache,
            )
            label_lines = _extract_label_lines(details)
            base_name = f"{file_name_prefix}{i:06d}"
            image_path = f"{generated_dataset_path}/{base_name}.png"
            label_path = f"{generated_dataset_path}/{base_name}.txt"

            cv2.imwrite(image_path, img)
            with open(label_path, "w", encoding="utf-8") as f:
                f.write(details)

            if save_overlays:
                annotated = annotate_img(img, details)
                cv2.imwrite(f"{generated_metadata_path}/{base_name}_overlay.png", annotated)

            generated += 1
            bar.next()

    return generated


def strict_prepare_card_paths(file_name_prefix: str = ""):
    source = count_gen_cards()
    plot_card_counts(source, f"{file_name_prefix}raw_")
    filtered, summary = filter_card_paths_strict(
        source, file_name_prefix=file_name_prefix
    )
    plot_card_counts(filtered, f"{file_name_prefix}strict_")
    _save_filter_summary_plot(summary, file_name_prefix=file_name_prefix)
    return filtered


def prepare_card_paths(
    file_name_prefix: str = "",
    use_strict_filter: bool = True,
    manual_allowlist_path: str | None = manual_allowlist_default_path,
):
    source = count_gen_cards()
    plot_card_counts(source, f"{file_name_prefix}raw_")

    current = source
    if use_strict_filter:
        strict_filtered, strict_summary = filter_card_paths_strict(
            current, file_name_prefix=file_name_prefix
        )
        plot_card_counts(strict_filtered, f"{file_name_prefix}strict_")
        _save_filter_summary_plot(strict_summary, file_name_prefix=file_name_prefix)
        current = strict_filtered

    if manual_allowlist_path:
        manual_filtered, manual_summary = filter_card_paths_manual_allowlist(
            current,
            allowlist_path=manual_allowlist_path,
            file_name_prefix=file_name_prefix,
        )
        plot_card_counts(manual_filtered, f"{file_name_prefix}manual_")
        _save_filter_summary_plot(
            manual_summary, file_name_prefix=f"{file_name_prefix}manual_"
        )
        current = manual_filtered

    return current


def annotate_img(img: MatLike, details: str):
    annotated = img.copy()
    cards, rects = string_to_image_data(details)
    for i in range(len(cards)):
        x1, y1, x2, y2 = rects[i]
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            card_names[cards[i]],
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )
    return annotated


def gather_generated_metadata(path: str, split_dir_structure: bool) -> list[ImageData]:
    results: list[ImageData] = []

    actual_path = path
    if split_dir_structure:
        actual_path = f"{path}/labels"

    for label in os.listdir(actual_path):
        if not label.endswith(".txt"):
            continue
        label_path = f"{actual_path}/{label}"
        with open(label_path, "r", encoding="utf-8") as f:
            details = f.read()
            cards, rects = string_to_image_data(details)
            results.append(ImageData(cards, rects))

    return results

def plot_andy_dataset_distribution():
    path = "./andy8744"
    test_data: list[ImageData] = gather_generated_metadata(f"{path}/test", split_dir_structure=True)
    train_data: list[ImageData] = gather_generated_metadata(f"{path}/train", split_dir_structure=True)
    valid_data: list[ImageData] = gather_generated_metadata(f"{path}/valid", split_dir_structure=True)
    plot_data_distribution(test_data, file_name_prefix="andy8744_test_")
    plot_data_distribution(train_data, file_name_prefix="andy8744_train_")
    plot_data_distribution(valid_data, file_name_prefix="andy8744_valid_")

def plot_data_distribution(image_data: list[ImageData], file_name_prefix: str = ""):
    # occurences of each card in the dataset
    card_counts = [0] * len(card_names)
    for data in image_data:
        for card_idx in data.card_ids:
            card_counts[card_idx] += 1

    x = np.arange(len(card_names))
    plt.figure(figsize=(max(12, len(card_names) / 2.5), 6))
    plt.bar(x, card_counts, width=0.6)
    plt.xticks(x, [card_names[i] for i in cards_in_order], rotation=90)
    plt.ylabel("Count")
    plt.title("Card distribution in generated dataset")
    plt.tight_layout()
    make_dirs(generated_metadata_path)
    plt.savefig(f"{generated_metadata_path}/{file_name_prefix}generated_card_distribution.png")

    # distribution of rectangles on the image (2d histogram of center points)
    centers_x = []
    centers_y = []
    for data in image_data:
        for rect in data.rectangles:
            x1, y1, x2, y2 = rect
            centers_x.append((x1 + x2) / 2)
            centers_y.append((y1 + y2) / 2)
    
    plt.figure(figsize=(6, 6))
    plt.hist2d(centers_x, centers_y, bins=40, range=[[0, 416], [0, 416]], cmap='Blues')
    plt.colorbar(label='Count')
    plt.xlabel('X center')
    plt.ylabel('Y center')
    plt.title('Distribution of card center points in generated dataset')
    plt.tight_layout()
    plt.savefig(f"{generated_metadata_path}/{file_name_prefix}generated_card_position_distribution.png")