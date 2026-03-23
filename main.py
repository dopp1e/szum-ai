import checks
import generation

import cv2


def main():
    check = checks.checkFolders()
    if not check:
        return
    bgs = generation.load_backgrounds()
    for bg in bgs:
        h, w = bg.shape[:2]
        print(f"{h} {w}")
    cards = generation.count_gen_cards()
    generation.plot_card_counts(cards)
    generation.normalize_card_amounts(cards, 100)
    generation.plot_card_counts(cards, "normalized_")
    img, rectangles = generation.generate_card_image(cards, bgs)
    cv2.imwrite(f"{generation.generated_metadata_path}/example.png", img)
    print(rectangles)


if __name__ == "__main__":
    main()
