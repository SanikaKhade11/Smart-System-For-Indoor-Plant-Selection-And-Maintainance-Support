import os
import pandas as pd
import re
import sys

# === CONFIGURATION ===
CSV_FILE = "indian_garden_plants_batch1.csv"   # your cleaned or original CSV file
IMAGES_FOLDER = "images"                       # folder where your plant images are stored
OUTPUT_CSV = "indianplants_with_images.csv"    # new output CSV with image paths


def normalize_name(name: str) -> str:
    """Normalize plant names for easier matching (e.g., 'Ficus carica' → 'ficus_carica')."""
    if pd.isna(name):
        return ""
    name = str(name).lower().strip()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def build_image_map(folder: str):
    """Scan the images folder and build a map of normalized_name → image_path."""
    image_map = {}
    supported_ext = (".jpg", ".jpeg", ".png", ".webp", "jfif")

    print(f"🖼️  Scanning folder: {folder}", flush=True)

    for file in os.listdir(folder):
        if file.lower().endswith(supported_ext):
            base = os.path.splitext(file)[0]
            norm = normalize_name(base)
            image_map[norm] = os.path.join(folder, file)

    print(f"✅ Found {len(image_map)} images in '{folder}'", flush=True)
    return image_map


def attach_images_to_csv(csv_file: str, image_folder: str, output_csv: str):
    """Attach image paths to plants based on their names."""
    print("🔹 Loading dataset...", flush=True)

    # Try UTF-8 and fallback to Latin-1 if needed
    try:
        df = pd.read_csv(csv_file, encoding="utf-8")
    except UnicodeDecodeError:
        print("⚠️ UTF-8 decoding failed, retrying with Latin-1...", flush=True)
        df = pd.read_csv(csv_file, encoding="latin1")
    except FileNotFoundError:
        print(f"❌ CSV file not found: {csv_file}", flush=True)
        return

    print(f"✅ Loaded {len(df)} rows from '{csv_file}'", flush=True)

    # Ensure PlantName column exists
        # Auto-detect name column
    possible_name_cols = [c for c in df.columns if "name" in c.lower()]
    if "PlantName" not in df.columns and possible_name_cols:
        df.rename(columns={possible_name_cols[0]: "PlantName"}, inplace=True)
        print(f"🔍 Auto-detected plant name column: '{possible_name_cols[0]}' → renamed to 'PlantName'", flush=True)
    elif "PlantName" not in df.columns:
        print("❌ Could not find any column containing 'name' in CSV. Please rename your plant name column to 'PlantName'.", flush=True)
        print(f"🧩 Available columns: {list(df.columns)}", flush=True)
        return


    # Build image map
    image_map = build_image_map(image_folder)

    # Attach images
    print("🔄 Matching plant names with images...", flush=True)
    image_paths = []
    matched, missing = 0, 0

    for name in df["PlantName"]:
        norm = normalize_name(name)
        img_path = image_map.get(norm, "")
        if img_path:
            matched += 1
        else:
            missing += 1
        image_paths.append(img_path)

    df["PlantImage"] = image_paths

    # Save output CSV
    try:
        df.to_csv(output_csv, index=False, encoding="utf-8")
    except PermissionError:
        print(f"❌ Permission denied when saving '{output_csv}'. Close Excel or any open file.", flush=True)
        return

    print("\n✅ Image mapping completed successfully!", flush=True)
    print(f"📁 Output file saved as: {output_csv}", flush=True)
    print(f"🌱 Total plants: {len(df)}", flush=True)
    print(f"   🖼️ Matched images: {matched}", flush=True)
    print(f"   🚫 Missing images: {missing}", flush=True)

    if missing > 0:
        print("\n💡 Tip: Ensure image filenames match the plant names (case-insensitive, spaces → underscores).", flush=True)


# === MAIN EXECUTION ===
if __name__ == "__main__":
    print("🌿 Plant Image Mapping Script Started", flush=True)
    print("-------------------------------------", flush=True)

    if not os.path.exists(CSV_FILE):
        print(f"❌ CSV file '{CSV_FILE}' not found in directory: {os.getcwd()}", flush=True)
        sys.exit(1)

    if not os.path.exists(IMAGES_FOLDER):
        print(f"⚠️ Images folder '{IMAGES_FOLDER}' not found in directory: {os.getcwd()}", flush=True)
        print("➡️ Please create the folder and add plant photos named like 'ficus_carica.jpg'", flush=True)
        sys.exit(1)

    attach_images_to_csv(CSV_FILE, IMAGES_FOLDER, OUTPUT_CSV)

    print("-------------------------------------", flush=True)
    print("🌸 Script finished running.", flush=True)
