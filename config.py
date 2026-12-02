from pathlib import Path

ROOT = Path(__file__).resolve().parent
#################### DATASET PREPARATION ####################
RAW_DATASET_DIR = Path(r"C:\Users\SBCAdmin\Documents\PROJECT\PROJECT_FILES\dataset\soybean_meal")
TASK = "regression"
FILENAME = "soybean_meal"
MANIFEST_FILENAME = ROOT / f"{FILENAME}_{TASK}.csv"

if TASK not in ["classification", "regression"]:
    raise ValueError(f"Invalid task: {TASK}. Must be one of 'classification', and 'regression'")

PREPROCESSED_DATASET_DIR = Path(r"C:\Users\SBCAdmin\Documents\PROJECT\PROJECT_FILES\for_training\regression\soybean_meal")

#################### TRAINING ####################
PTH_MODEL_OUTPUT_LOCATION = ROOT / "models" / "pth" / "soybean_meal.pth"
ONNX_MODEL_OUTPUT_LOCATION = ROOT / "models" / "onnx" / "soybean_meal.onnx"
EPOCHS = 3000
BATCH_SIZE = 32


def check_config(is_notebook: bool = False):
    print("CHECK CONFIGURATION DETAILS:")
    print(f"RAW DATASET DIR: {RAW_DATASET_DIR}")
    print(f"TASK: {TASK}")
    print(f"MANIFEST FILENAME (same dir as this file): {MANIFEST_FILENAME}")
    print(f"PREPROCESSED DATASET DIR: {PREPROCESSED_DATASET_DIR}")
    print(f"PTH MODEL OUTPUT: {PTH_MODEL_OUTPUT_LOCATION}")
    print(f"ONNX MODEL OUTPUT: {ONNX_MODEL_OUTPUT_LOCATION}")
    print(f"EPOCHS: {EPOCHS}")
    print(f"BATCH SIZE: {BATCH_SIZE}")
    
    if is_notebook:
        print("Review the configuration above before running the next cell.")
        return

    can_proceed = (
        input("Is the configuration correct? [y/n]: ").strip().lower() == "y"
    )

    if not can_proceed:
        raise RuntimeError(
            "Did not continue because the configuration is not correct yet."
        )

    print("Configuration confirmed. Continuing...")