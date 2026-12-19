
import os
import shutil
import cv2
import imagehash
import pandas as pd

from PIL import Image, ImageOps
from pathlib import Path
from itertools import combinations

# -------------------------------
# CONFIGURATION
# -------------------------------

SOURCE = Path(r"C:\Pics\Vinay_Selected")
OUTPUT = SOURCE / "Photo_Filtered_Output"

BLUR_THRESHOLD = 100
SIMILARITY_THRESHOLD = 8

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# -------------------------------
# PHOTO ANALYSIS
# -------------------------------

def get_blur_score(path):
    try:
        image = cv2.imread(str(path))
        if image is None:
            return 0

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (800, 800),
                          interpolation=cv2.INTER_AREA)

        return cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()

    except Exception:
        return 0


def get_photo_hash(path):
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            return imagehash.phash(img)

    except Exception:
        return None


# -------------------------------
# GROUP SIMILAR PHOTOS
# -------------------------------

def find_similar_groups(photo_data):

    count = len(photo_data)
    parent = list(range(count))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    valid = [
        i for i, item in enumerate(photo_data)
        if item["hash"] is not None
    ]

    for i, j in combinations(valid, 2):
        distance = (
            photo_data[i]["hash"] -
            photo_data[j]["hash"]
        )

        if distance <= SIMILARITY_THRESHOLD:
            union(i, j)

    groups = {}

    for i in range(count):
        root = find(i)
        groups.setdefault(root, []).append(i)

    return list(groups.values())


# -------------------------------
# MAIN PROCESSING
# -------------------------------

def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    selection_dir = OUTPUT / "Client_Selection"
    similar_dir = OUTPUT / "Similar_Groups"
    blurry_dir = OUTPUT / "Blurry_Review"

    for folder in [selection_dir, similar_dir, blurry_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    photos = [
        p for p in SOURCE.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and OUTPUT not in p.resolve().parents
    ]

    print(f"Found {len(photos)} photos.")

    photo_data = []

    # Analyze each image
    for number, photo in enumerate(photos, 1):

        print(f"Analyzing {number}/{len(photos)}: {photo.name}")

        score = get_blur_score(photo)
        photo_hash = get_photo_hash(photo)

        photo_data.append({
            "path": photo,
            "name": photo.name,
            "blur_score": round(score, 2),
            "hash": photo_hash
        })

    # Identify similar photos
    groups = find_similar_groups(photo_data)

    report = []
    group_number = 0

    for group in groups:

        group_number += 1

        # Find sharpest photo in the group
        best_index = max(
            group,
            key=lambda i: photo_data[i]["blur_score"]
        )

        best_photo = photo_data[best_index]

        # Copy best image to client selection
        if best_photo["blur_score"] >= BLUR_THRESHOLD:

            destination = selection_dir / best_photo["name"]

            if destination.exists():
                destination = selection_dir / (
                    f"{group_number}_{best_photo['name']}"
                )

            shutil.copy2(best_photo["path"], destination)

        # Copy all images in similar groups
        if len(group) > 1:

            group_folder = similar_dir / f"Group_{group_number:03d}"
            group_folder.mkdir(exist_ok=True)

            for index in group:
                item = photo_data[index]
                shutil.copy2(
                    item["path"],
                    group_folder / item["name"]
                )

        # Find potentially blurry images
        for index in group:

            item = photo_data[index]

            if item["blur_score"] < BLUR_THRESHOLD:

                destination = blurry_dir / item["name"]

                if destination.exists():
                    destination = blurry_dir / (
                        f"{group_number}_{item['name']}"
                    )

                shutil.copy2(item["path"], destination)

            report.append({
                "Photo": item["name"],
                "Blur_Score": item["blur_score"],
                "Group": f"Group_{group_number:03d}",
                "Is_Sharp": item["blur_score"] >= BLUR_THRESHOLD,
                "Selected": index == best_index
            })

    # Export CSV report
    df = pd.DataFrame(report)

    df.to_csv(
        OUTPUT / "Photo_Report.csv",
        index=False
    )

    print("\nPROCESSING COMPLETED!")
    print(f"Total photos: {len(photos)}")
    print(f"Similar groups: {sum(len(g) > 1 for g in groups)}")
    print(f"Client selection: {len(list(selection_dir.iterdir()))}")
    print(f"Output folder: {OUTPUT}")


if __name__ == "__main__":
    main()
