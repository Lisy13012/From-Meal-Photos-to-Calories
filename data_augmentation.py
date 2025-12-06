"""
Data augmentation by rotations (train set only).

- Random 80/20 train/validation split
- Train images are augmented with 90°, 180°, 270° rotations
- Validation images are kept only as original
- Outputs a new metadata CSV and an imagery folder hierarchy.
"""

import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split


def rotate_image(image, angle: int):
    """Rotate an image by a given angle (degrees)."""
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # Generic rotation for arbitrary angles
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h))


def augment_train_only(root_dir, metadata_csv, output_dir, angles=None):
    """
    Augment only the train set (rotations); keep validation set as-is.

    Args:
    -root_dir: root path of the Nutrition5k dataset
        - metadata_csv: path to input metadata CSV
        -output_dir: folder where augmented dataset will be written
        -  angles: list of rotation angles, e.g. [90, 180, 270]
    """
    if angles is None:
        angles = [90, 180, 270]


    # Load metadata
    df = pd.read_csv(metadata_csv)
    print(f"
Original dataset: {len(df)} images")

    # 80/20 split, same seed as training
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"Train: {len(train_df)} images")
    print(f"Val:   {len(val_df)} images")

    # Prepare output directories
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    imagery_out = output_path / "imagery"
    imagery_out.mkdir(exist_ok=True)

    print(f"
Output directory: {output_dir}")
    print(f"Applied rotations: {angles}°")

    new_rows = []
    train_original_count = 0
    train_augmented_count = 0
    val_count = 0
    skipped = 0

    # TRAIN WITH AUGMENTATION

    for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Train"):
        dish_id = row["dish_id"]
        calories = row["calories"]

        candidate_paths = [
            Path(root_dir) / "imagery" / "realsense_overhead" / dish_id / "rgb.png",
            Path(root_dir) / "imagery" / "phone_overhead" / dish_id / "rgb.png",
        ]

        image_path = None
        for p in candidate_paths:
            if p.exists():
                image_path = p
                break

        if image_path is None:
            skipped += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            skipped += 1
            continue

        # 1) Save original image
        original_dir = imagery_out / dish_id
        original_dir.mkdir(exist_ok=True)
        cv2.imwrite(str(original_dir / "rgb.png"), image)

        new_rows.append(
            {
                "dish_id": dish_id,
                "calories": calories,
                "split": "train",
                "augmentation": "original",
            }
        )
        train_original_count += 1

        # 2) Save rotated versions
        for angle in angles:
            rotated = rotate_image(image, angle)
            aug_dish_id = f"{dish_id}_rot{angle}"
            aug_dir = imagery_out / aug_dish_id
            aug_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(aug_dir / "rgb.png"), rotated)

            new_rows.append(
                {
                    "dish_id": aug_dish_id,
                    "calories": calories,
                    "split": "train",
                    "augmentation": f"rotation_{angle}",
                }
            )
            train_augmented_count += 1

    #VALIDATION WITHOUT AUGMENTATION 

    for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Val"):
        dish_id = row["dish_id"]
        calories = row["calories"]

        candidate_paths = [
            Path(root_dir) / "imagery" / "realsense_overhead" / dish_id / "rgb.png",
            Path(root_dir) / "imagery" / "phone_overhead" / dish_id / "rgb.png",
        ]

        image_path = None
        for p in candidate_paths:
            if p.exists():
                image_path = p
                break

        if image_path is None:
            skipped += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            skipped += 1
            continue

        original_dir = imagery_out / dish_id
        original_dir.mkdir(exist_ok=True)
        cv2.imwrite(str(original_dir / "rgb.png"), image)

        new_rows.append(
            {
                "dish_id": dish_id,
                "calories": calories,
                "split": "val",
                "augmentation": "original",
            }
        )
        val_count += 1

    # SAVE NEW METADATA 
    new_df = pd.DataFrame(new_rows)
    output_csv = output_path / "metadata_augmented.csv"
    new_df.to_csv(output_csv, index=False)

    total = train_original_count + train_augmented_count + val_count

    print(f"Train original:   {train_original_count}")
    print(f"Train augmented:  {train_augmented_count}")
    print(f"Train total:      {train_original_count + train_augmented_count}")
    print(f"Val original:     {val_count}")
    print(f"Total:            {total}")
    print(f"Skipped images:   {skipped}")
    print(f"Metadata CSV:     {output_csv}")
    print(f"Images root:      {imagery_out}")
    if train_original_count > 0:
        factor = (train_original_count + train_augmented_count) / float(train_original_count)
        print(f"Effective train size multiplier: x{factor:.1f}")


if __name__ == "__main__":
    # Example local paths – adapt to your system
    ROOT_DIR = "/Users/marieimad/Downloads/nutrition5k_dataset"
    METADATA_CSV = "/Users/marieimad/Downloads/nutrition5k_dataset/nutrition5k_metadata_clean.csv"
    OUTPUT_DIR = "/Users/marieimad/Downloads/nutrition5k_augmented"
    ANGLES = [90, 180, 270]

    augment_train_only(
        root_dir=ROOT_DIR,
        metadata_csv=METADATA_CSV,
        output_dir=OUTPUT_DIR,
        angles=ANGLES,
    )
