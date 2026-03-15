"""
Dataset Download & Preparation Script
=====================================
Downloads and organizes all datasets required for the Smart Traffic AI system:
1. Ambulance Dataset (Kaggle) - ambulance vs non-ambulance classification
2. Emergency Vehicles Identification (Kaggle) - emergency vs non-emergency
3. Accident Images Analysis Dataset (GitHub) - accident detection

Usage:
    python datasets/download_datasets.py

Prerequisites:
    - Kaggle API credentials (~/.kaggle/kaggle.json)
    - Or manually download and extract datasets into datasets/ folder
"""

import os
import sys
import zipfile
import shutil
import subprocess
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent
AMBULANCE_DIR = BASE_DIR / "ambulance_dataset"
EMERGENCY_DIR = BASE_DIR / "emergency_vehicle_dataset"
ACCIDENT_DIR = BASE_DIR / "accident_dataset"


def download_kaggle_dataset(dataset_slug: str, output_dir: Path):
    """Download a dataset from Kaggle using the Kaggle CLI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"Downloading: {dataset_slug}")
    print(f"Destination: {output_dir}")
    print(f"{'='*60}")

    try:
        subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", dataset_slug,
                "-p", str(output_dir),
                "--unzip"
            ],
            check=True,
            capture_output=True,
            text=True
        )
        print(f"✅ Successfully downloaded: {dataset_slug}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to download {dataset_slug}")
        print(f"   Error: {e.stderr}")
        print(f"\n   Manual download instructions:")
        print(f"   1. Visit: https://www.kaggle.com/datasets/{dataset_slug}")
        print(f"   2. Click 'Download' button")
        print(f"   3. Extract contents to: {output_dir}")
        return False
    except FileNotFoundError:
        print(f"❌ Kaggle CLI not found. Install with: pip install kaggle")
        return False


def download_github_dataset(repo_url: str, output_dir: Path):
    """Download accident dataset from GitHub as a ZIP file."""
    import urllib.request
    import stat

    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert git URL to ZIP download URL
    # https://github.com/user/repo.git -> https://github.com/user/repo/archive/refs/heads/main.zip
    zip_url = repo_url.replace(".git", "") + "/archive/refs/heads/main.zip"

    print(f"\n{'='*60}")
    print(f"Downloading: Accident Images Analysis Dataset")
    print(f"Source: {zip_url}")
    print(f"Destination: {output_dir}")
    print(f"{'='*60}")

    zip_path = output_dir / "dataset.zip"

    try:
        print(f"   Downloading ZIP file...")
        urllib.request.urlretrieve(zip_url, str(zip_path))
        print(f"   Extracting...")

        with zipfile.ZipFile(str(zip_path), "r") as zf:
            zf.extractall(str(output_dir))

        # The ZIP extracts to a subfolder like "RepoName-main/"
        # Move its contents up one level
        extracted_dirs = [d for d in output_dir.iterdir() if d.is_dir() and d.name.endswith("-main")]
        if extracted_dirs:
            extracted_dir = extracted_dirs[0]
            for item in extracted_dir.iterdir():
                dest = output_dir / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dest)
            shutil.rmtree(extracted_dir)

        # Clean up the zip file
        zip_path.unlink(missing_ok=True)

        # Count downloaded images
        img_count = sum(
            1 for f in output_dir.rglob("*")
            if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        )
        print(f"✅ Successfully downloaded accident dataset ({img_count} images)")
        return True

    except Exception as e:
        print(f"❌ Failed to download from GitHub")
        print(f"   Error: {e}")
        print(f"\n   Manual download instructions:")
        print(f"   1. Visit: {repo_url.replace('.git', '')}")
        print(f"   2. Click 'Code' → 'Download ZIP'")
        print(f"   3. Extract contents to: {output_dir}")
        # Clean up partial download
        if zip_path.exists():
            zip_path.unlink(missing_ok=True)
        return False


def organize_emergency_datasets():
    """
    Merge ambulance and emergency vehicle datasets into a unified structure:
    emergency_vehicle_dataset/
        train/
            emergency/
            non_emergency/
        val/
            emergency/
            non_emergency/
    """
    print(f"\n{'='*60}")
    print("Organizing emergency vehicle datasets...")
    print(f"{'='*60}")

    merged_dir = EMERGENCY_DIR / "merged"
    for split in ["train", "val"]:
        for cls in ["emergency", "non_emergency"]:
            (merged_dir / split / cls).mkdir(parents=True, exist_ok=True)

    # Count files moved
    count = 0

    # Walk through ambulance dataset and categorize
    if AMBULANCE_DIR.exists():
        for img_file in AMBULANCE_DIR.rglob("*"):
            if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                # Determine class from parent folder name
                parent_name = img_file.parent.name.lower()
                if "emergency" in parent_name and "non" not in parent_name:
                    cls = "emergency"
                else:
                    cls = "non_emergency"

                # Check if it was already grouped in train/val (if run twice)
                if "val" in str(img_file.parent.parent):
                    split = "val"
                elif "train" in str(img_file.parent.parent):
                    split = "train"
                else:
                    split = "train" if hash(img_file.name) % 5 != 0 else "val"
                dest = merged_dir / split / cls / f"amb_{img_file.name}"
                shutil.copy2(img_file, dest)
                count += 1

    # Walk through emergency vehicle identification dataset
    if EMERGENCY_DIR.exists():
        for img_file in EMERGENCY_DIR.rglob("*"):
            if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                if "merged" in str(img_file):
                    continue  # Skip already-merged files

                parent_name = img_file.parent.name.lower()
                if "emergency" in parent_name and "non" not in parent_name:
                    cls = "emergency"
                else:
                    cls = "non_emergency"

                if "val" in str(img_file.parent.parent):
                    split = "val"
                elif "train" in str(img_file.parent.parent):
                    split = "train"
                else:
                    split = "train" if hash(img_file.name) % 5 != 0 else "val"
                dest = merged_dir / split / cls / f"ev_{img_file.name}"
                shutil.copy2(img_file, dest)
                count += 1

    print(f"✅ Organized {count} images into merged dataset")

    # Print summary
    for split in ["train", "val"]:
        for cls in ["emergency", "non_emergency"]:
            d = merged_dir / split / cls
            n = len(list(d.glob("*"))) if d.exists() else 0
            print(f"   {split}/{cls}: {n} images")


def organize_accident_dataset():
    """
    Organize accident dataset into train/val structure:
    accident_dataset/
        train/
            accident/
            non_accident/
        val/
            accident/
            non_accident/
    """
    print(f"\n{'='*60}")
    print("Organizing accident dataset...")
    print(f"{'='*60}")

    organized_dir = ACCIDENT_DIR / "organized"
    for split in ["train", "val"]:
        for cls in ["accident", "non_accident"]:
            (organized_dir / split / cls).mkdir(parents=True, exist_ok=True)

    count = 0

    if ACCIDENT_DIR.exists():
        for img_file in ACCIDENT_DIR.rglob("*"):
            if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                if "organized" in str(img_file):
                    continue

                parent_name = img_file.parent.name.lower()
                # Check various naming conventions
                if any(kw in parent_name for kw in ["accident", "crash", "collision"]):
                    if "non" in parent_name or "no" == parent_name[:2]:
                        cls = "non_accident"
                    else:
                        cls = "accident"
                elif "normal" in parent_name or "non" in parent_name:
                    cls = "non_accident"
                else:
                    cls = "accident"  # Default to accident for ambiguous

                if "val" in str(img_file.parent.parent):
                    split = "val"
                elif "train" in str(img_file.parent.parent):
                    split = "train"
                else:
                    split = "train" if hash(img_file.name) % 5 != 0 else "val"
                dest = organized_dir / split / cls / img_file.name
                shutil.copy2(img_file, dest)
                count += 1

    print(f"✅ Organized {count} images into accident dataset")

    for split in ["train", "val"]:
        for cls in ["accident", "non_accident"]:
            d = organized_dir / split / cls
            n = len(list(d.glob("*"))) if d.exists() else 0
            print(f"   {split}/{cls}: {n} images")


def print_summary():
    """Print final dataset summary."""
    print(f"\n{'='*60}")
    print("📊 DATASET SUMMARY")
    print(f"{'='*60}")

    datasets = {
        "Ambulance Dataset": AMBULANCE_DIR,
        "Emergency Vehicle Dataset": EMERGENCY_DIR,
        "Accident Dataset": ACCIDENT_DIR,
    }

    for name, path in datasets.items():
        if path.exists():
            total_files = sum(1 for _ in path.rglob("*") if _.is_file())
            total_images = sum(
                1 for f in path.rglob("*")
                if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
            )
            print(f"\n  📁 {name}: {path}")
            print(f"     Total files: {total_files}")
            print(f"     Total images: {total_images}")
        else:
            print(f"\n  ⚠️  {name}: NOT FOUND at {path}")


def main():
    print("🚦 Smart Traffic AI - Dataset Download & Preparation")
    print("=" * 60)

    # Step 1: Download datasets
    kaggle_success = True
    kaggle_success &= download_kaggle_dataset(
        "mahmoudshaheen1134/ambulance-dataset", AMBULANCE_DIR
    )
    kaggle_success &= download_kaggle_dataset(
        "abhisheksinghblr/emergency-vehicles-identification", EMERGENCY_DIR
    )
    github_success = download_github_dataset(
        "https://github.com/mghatee/Accident-Images-Analysis-Dataset.git",
        ACCIDENT_DIR
    )

    # Step 2: Organize datasets
    organize_emergency_datasets()
    organize_accident_dataset()

    # Step 3: Print summary
    print_summary()

    if not kaggle_success:
        print("\n⚠️  Some Kaggle downloads failed.")
        print("   Ensure your Kaggle API key is configured:")
        print("   1. Go to kaggle.com → Settings → API → Create New Token")
        print("   2. Place kaggle.json in ~/.kaggle/ or C:\\Users\\<YOU>\\.kaggle\\")
        print("   3. Re-run this script")

    print("\n✅ Dataset preparation complete!")


if __name__ == "__main__":
    main()
