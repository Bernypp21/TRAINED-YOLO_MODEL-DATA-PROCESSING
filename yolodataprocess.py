import os
import pandas as pd
from pathlib import Path
import shutil

# Setup Root and Input Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = PROJECT_ROOT / "dataset" / "test"
TRAIN_DIR = PROJECT_ROOT / "dataset" / "train"
VAL_DIR = PROJECT_ROOT / "dataset" / "validate"

# Map splits to their corresponding image directories and CSV paths
splits = {
    "train": {"img_dir": TRAIN_DIR, "csv_path": TRAIN_DIR / "train.csv"},
    "val": {"img_dir": VAL_DIR, "csv_path": VAL_DIR / "validate.csv"},
    "test": {"img_dir": TEST_DIR, "csv_path": TEST_DIR / "test.csv"}
}

# Setup YOLO Root Output Directory
YOLO_DATA = PROJECT_ROOT / "dataPath" 

def get_sex_age(age, sex):
    '''
     A Helper function that will return the target folder name
     INPUT: AGE of the bird and sex of the bird
     OUTPUT: class the bird should be in or None if not identified
    '''
    age = str(age).strip().lower()
    sex = str(sex).strip().upper()

    if sex == "M":
        return "A_male" if age == "ad" else "y_male"
    elif sex == "F":
        return "A_female" if age == "ad" else "y_female"
    else:
        return None

# --- Clear out previous corrupted dataPath attempts completely ---
if YOLO_DATA.exists():
    print("Wiping old dataPath folder to start clean...")
    shutil.rmtree(YOLO_DATA)

# Automatically create the required nested YOLO folder structure
for split_name, paths in splits.items():
    if not paths["csv_path"].exists():
       print(f"Skipping {split_name}: CSV not found at {paths['csv_path']}")
       continue

    df = pd.read_csv(paths["csv_path"])
    print(f"\n--- Processing {split_name} split ---")

    for index, rows in df.iterrows():
        filename_raw = str(rows["filename"])
        age = rows["age"]
        sex = rows["sex"]
        folder_class = get_sex_age(age, sex)
        
        if not folder_class:
            continue
        
        # 🔥 FIX: Clean up the CSV path if it mistakenly includes 'A_female/' or 'A_male/'
        # This converts 'A_female/2008/IMG_0294.JPG' -> '2008/IMG_0294.JPG'
        path_parts = Path(filename_raw).parts
        if path_parts[0] in ["A_female", "A_male", "y_female", "y_male"]:
            clean_relative_path = Path(*path_parts[1:])
        else:
            clean_relative_path = Path(filename_raw)

        # Exact location of the source image on your disk
        src_path = paths["img_dir"] / clean_relative_path
        
        # Flattened destination path: dataPath/train/A_female/IMG_0294.JPG
        pure_filename = Path(filename_raw).name
        dest_dir = YOLO_DATA / split_name / folder_class
        dest_path = dest_dir / pure_filename
        
        # Safely copy if file is verified on disk
        if src_path.exists():
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(src_path, dest_path)
        else:
            # Helpful debugging print if things are still missing
            if index < 5: 
                print(f"  ⚠️ File not found, checked: {src_path}")

print("\n🎉 YOLO dataset structure successfully created and completely flattened!")