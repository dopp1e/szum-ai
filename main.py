import checks
import generation
import argparse
import random


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Generate a small pilot batch (default 12 images).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=15000,
        help="Number of images to generate in full mode.",
    )
    parser.add_argument(
        "--pilot-count",
        type=int,
        default=12,
        help="Number of images to generate in pilot mode.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Skip dataset checksum verification.",
    )
    parser.add_argument(
        "--min-visibility",
        type=float,
        default=0.7,
        help="Minimum visible fraction required to keep a corner label (0..1).",
    )
    parser.add_argument(
        "--corner-mode",
        choices=["opposite", "all", "adaptive"],
        default="opposite",
        help="Corner labeling mode: opposite=TL+BR, all=all 4 corners, adaptive=only visible symbol-like corners.",
    )
    parser.add_argument(
        "--allowlist-path",
        default=generation.manual_allowlist_default_path,
        help="Path to manual source-image allowlist; only listed images are allowed.",
    )
    parser.add_argument(
        "--skip-manual-allowlist",
        action="store_true",
        help="Disable manual allowlist filtering and use all strict-filtered images.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.skip_checks:
        check = checks.checkFolders()
        if not check:
            return

    random.seed(args.seed)

    print("Loading backgrounds...")
    bgs = generation.load_backgrounds()
    if not bgs:
        print("No valid backgrounds found in ./img/bg")
        return
    
    print("Preparing metadata...")
    generation.plot_andy_dataset_distribution()

    print("Preparing strict-filtered source cards...")
    allowlist_path = None if args.skip_manual_allowlist else args.allowlist_path
    cards = generation.prepare_card_paths(
        file_name_prefix="pilot_" if args.pilot else "",
        use_strict_filter=True,
        manual_allowlist_path=allowlist_path,
    )
    if any(len(paths) == 0 for paths in cards):
        print("At least one class has no accepted source images after filtering.")
        if not args.skip_manual_allowlist:
            print(f"Manual allowlist path: {args.allowlist_path}")
            print("If this is your first run, edit the generated allowlist and uncomment approved paths.")
            print("You can bypass this step temporarily with --skip-manual-allowlist.")
        print("You can also relax strict thresholds in generation.strict_quality_thresholds.")
        return

    target_count = args.pilot_count if args.pilot else args.count
    prefix = "pilot_" if args.pilot else "run_"

    print(f"Generating {target_count} images...")
    try:
        generated = generation.generate_dataset(
            cards,
            bgs,
            image_count=target_count,
            file_name_prefix=prefix,
            save_overlays=args.pilot,
            min_visibility=args.min_visibility,
            corner_mode=args.corner_mode,
        )
    except ValueError as e:
        print(str(e))
        print("Try relaxing filters or approving more sources in the manual allowlist.")
        return
    print(f"Done. Generated {generated} images in {generation.generated_dataset_path}")
    print(f"Metadata and overlays are in {generation.generated_metadata_path}")


if __name__ == "__main__":
    main()
