import os
import random
import shutil
import copy
import matplotlib.pyplot as plt
import numpy as np

from generation import string_to_image_data, card_names

split_seed = "SZUM-SPLIT-SEED"

# from: https://www.geeksforgeeks.org/python/copy-files-and-rename-in-python/
def copy_file(src_path: str, dest_path: str):
	# Copy the file
	shutil.copy(src_path, dest_path)

def split_dataset(images: list[str], labels: list[str], seed_offset: str, split_ratios=(0.7, 0.2, 0.1)):
    # shuffle the dataset using the split seed
    combined = list(zip(images, labels))
    random.Random(split_seed + seed_offset).shuffle(combined)
    images[:], labels[:] = zip(*combined)

    # split the dataset according to the provided ratios
    total = len(images)
    train_end = int(total * split_ratios[0])
    valid_end = train_end + int(total * split_ratios[1])

    train_images = images[:train_end]
    train_labels = labels[:train_end]
    valid_images = images[train_end:valid_end]
    valid_labels = labels[train_end:valid_end]
    test_images = images[valid_end:]
    test_labels = labels[valid_end:]

    return (train_images, train_labels), (valid_images, valid_labels), (test_images, test_labels)

def save_split(split: tuple[list[str], list[str]], split_name: str, output_dir: str):
    images, labels = split
    split_dir = os.path.join(output_dir, split_name)
    os.makedirs(os.path.join(split_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(split_dir, "labels"), exist_ok=True)

    for img_path, label_path in zip(images, labels):
        img_filename = os.path.basename(img_path)
        label_filename = os.path.basename(label_path)
        copy_file(img_path, os.path.join(split_dir, "images"))
        copy_file(label_path, os.path.join(split_dir, "labels"))

def describe_split(split: tuple[list[str], list[str]], output_dir: str):
    _, labels = split
    card_id_counts = {}
    chosen_image_counts = {}
    background_counts = {}
    card_type_counts = {}
    more_graphs = False
    for label_path in labels:
        with open(label_path, "r", encoding="utf-8") as f:
            details = f.read()
            cards, _, chosen_images, background, card_type = string_to_image_data(details)
            additional_details_available = True
            if len(chosen_images) == 0 or background == -1 or card_type == -1:
                additional_details_available = False
            for i in range(len(cards)):
                card_id_counts[cards[i]] = card_id_counts.get(cards[i], 0) + 1
                if additional_details_available:
                    temp = chosen_image_counts.get(cards[i], {})
                    temp[chosen_images[i]] = temp.get(chosen_images[i], 0) + 1
                    chosen_image_counts[cards[i]] =  temp
            if additional_details_available:
                background_counts[background] = background_counts.get(background, 0) + 1
                card_type_counts[card_type] = card_type_counts.get(card_type, 0) + 1
                more_graphs = True
    
    print(card_type_counts)
    print(background_counts)

    # plot the distributions
    card_counts = [0] * len(card_names)
    for key in card_id_counts:
        card_counts[key] = card_id_counts[key]

    plt.figure(figsize=(max(12, len(card_names) / 2.5), 6))
    x = np.arange(len(card_names))
    plt.bar(x, card_counts, width=0.6)
    plt.bar(card_id_counts.keys(), card_id_counts.values())
    plt.title("Card distribution in generated dataset")
    plt.xlabel("Card ID")
    plt.ylabel("Count")
    plt.xticks(x, card_names, rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "card_id_distribution.png"))

    if more_graphs:
        chosen_ids = []
        for card_id in chosen_image_counts:
            for chosen_image_id in chosen_image_counts[card_id]:
                try:
                    chosen_ids.append(int(chosen_image_id))
                except Exception:
                    pass

        if len(chosen_ids) > 0:
            max_chosen_id = max(chosen_ids)
            num_chosen = max_chosen_id + 1
            num_cards = len(card_names)

            matrix = np.zeros((num_chosen, num_cards), dtype=int)
            for card_id, chosen_dict in chosen_image_counts.items():
                for chosen_image_id, cnt in chosen_dict.items():
                    try:
                        cid = int(chosen_image_id)
                    except Exception:
                        continue
                    if 0 <= cid < num_chosen and 0 <= card_id < num_cards:
                        matrix[cid, card_id] = cnt

            plt.figure(figsize=(max(12, num_cards / 2.5), max(6, num_chosen / 2)))
            im = plt.imshow(matrix, cmap='Blues', aspect='auto', origin='lower')
            plt.colorbar(im, label='Count')
            plt.title("Chosen Image Usage per Card (heatmap)")
            plt.xlabel("Card")
            plt.ylabel("Chosen Image ID")
            x = np.arange(num_cards)
            plt.xticks(x, card_names, rotation=90)
            y = np.arange(num_chosen)
            plt.yticks(y)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "chosen_image_distribution.png"))
            plt.close()
        else:
            # Fallback: nothing to plot
            plt.figure()
            plt.text(0.5, 0.5, 'No chosen-image data available', ha='center', va='center')
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "chosen_image_distribution.png"))
            plt.close()

        plt.figure(figsize=(12, 8))
        plt.bar(background_counts.keys(), background_counts.values())
        plt.title("Background Distribution")
        plt.xlabel("Background ID")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "background_distribution.png"))
        plt.close()

        plt.figure(figsize=(12, 8))
        plt.bar(card_type_counts.keys(), card_type_counts.values())
        plt.title("Card Type Distribution")
        plt.xlabel("Card Type ID")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "card_type_distribution.png"))
        plt.close()


def make_splits(og_images: list[str], og_labels: list[str], gen_images: list[str], gen_labels: list[str]):
    # 1. og dataset
    og_train, og_valid, og_test = split_dataset(og_images, og_labels, seed_offset="OG")

    # 2. generated dataset
    gen_train, gen_valid, gen_test = split_dataset(gen_images, gen_labels, seed_offset="GEN")

    # 3. mixed dataset
    mixed_images = og_images + gen_images
    mixed_labels = og_labels + gen_labels
    mixed_train, mixed_valid, mixed_test = split_dataset(mixed_images, mixed_labels, seed_offset="MIXED")

    # 4. mixed dataset, but replace validation with part of train
    mixed_train_copy = copy.deepcopy(mixed_train)
    mixed_train_copy = list(zip(mixed_train_copy[0], mixed_train_copy[1]))
    random.Random(split_seed + "MIXED_VALID").shuffle(mixed_train_copy)
    valid_size = int(len(mixed_train_copy[0]) / 0.7 * 0.2)
    mixed_train_based_valid = mixed_train_copy[0][:valid_size]
    mixed_train_based_valid_labels = mixed_train_copy[1][:valid_size]
    mixed_train_based_valid_split = (mixed_train_based_valid, mixed_train_based_valid_labels)

    # clear the output directory if it exists
    if os.path.exists("splits"):
        shutil.rmtree("splits")
    
    output_dir = "splits"
    save_split(og_train, "train", os.path.join(output_dir, "og"))
    save_split(og_valid, "valid", os.path.join(output_dir, "og"))
    save_split(og_test, "test", os.path.join(output_dir, "og"))

    save_split(gen_train, "train", os.path.join(output_dir, "gen"))
    save_split(gen_valid, "valid", os.path.join(output_dir, "gen"))
    save_split(gen_test, "test", os.path.join(output_dir, "gen"))

    save_split(mixed_train, "train", os.path.join(output_dir, "mixed"))
    save_split(mixed_valid, "valid", os.path.join(output_dir, "mixed"))
    save_split(mixed_test, "test", os.path.join(output_dir, "mixed"))

    save_split(mixed_train, "train", os.path.join(output_dir, "mixed_train_valid"))
    save_split(mixed_train_based_valid_split, "valid", os.path.join(output_dir, "mixed_train_valid"))
    save_split(mixed_test, "test", os.path.join(output_dir, "mixed_train_valid"))

    # for each split, plot the distribution of card ids in the labels, chosen images, backgrounds, and card types (if available)
    describe_split(og_train, os.path.join(output_dir, "og", "train"))
    describe_split(og_valid, os.path.join(output_dir, "og", "valid"))
    describe_split(og_test, os.path.join(output_dir, "og", "test"))

    describe_split(gen_train, os.path.join(output_dir, "gen", "train"))
    describe_split(gen_valid, os.path.join(output_dir, "gen", "valid"))
    describe_split(gen_test, os.path.join(output_dir, "gen", "test"))

    describe_split(mixed_train, os.path.join(output_dir, "mixed", "train"))
    describe_split(mixed_valid, os.path.join(output_dir, "mixed", "valid"))
    describe_split(mixed_test, os.path.join(output_dir, "mixed", "test"))

    describe_split(mixed_train_based_valid_split, os.path.join(output_dir, "mixed_train_valid", "valid"))


def main():
    # collect the "og" (andy8744) dataset
    og_dir = "andy8744"
    folders = [ f"{og_dir}/test", f"{og_dir}/train", f"{og_dir}/valid" ]
    og_images: list[str] = []
    og_labels: list[str] = []
    for folder in folders:
        for filename in os.listdir(folder + "/images"):
            og_images.append(folder + "/images/" + filename)
            og_labels.append(folder + "/labels/" + filename.replace(".jpg", ".txt"))

    print(len(og_images), len(og_labels))

    gen_images: list[str] = []
    gen_labels: list[str] = []
    for filename in os.listdir("img/dataset"):
        if filename.startswith("run_") and filename.endswith(".png"):
            gen_images.append("img/dataset/" + filename)
            gen_labels.append("img/dataset/" + filename.replace(".png", ".txt"))

    print(len(gen_images), len(gen_labels))

    make_splits(og_images, og_labels, gen_images, gen_labels)

if __name__ == "__main__":
    main()