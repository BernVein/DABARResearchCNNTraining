from pathlib import Path

ROOT = Path(__file__).resolve().parent
#################### DATASET PREPARATION ####################
RAW_DATASET_DIR = Path(r"C:\Users\SBCAdmin\Documents\PROJECT\PROJECT_FILES\dataset\rice_bran_medlings_tapped")
TASK = "regression"
FILENAME = "rice_bran_medlings_tapped"
MANIFEST_FILENAME = ROOT / f"{FILENAME}_{TASK}.csv"

if TASK not in ["classification", "regression"]:
    raise ValueError(f"Invalid task: {TASK}. Must be one of 'classification', and 'regression'")

PREPROCESSED_DATASET_DIR = Path(r"C:\Users\SBCAdmin\Documents\PROJECT\PROJECT_FILES\for_training\regression\rice_bran_medlings_tapped")

PREPARE_WORKERS = 8

#################### TRAINING ####################
PTH_MODEL_OUTPUT_LOCATION = ROOT / "models" / "pth" / "rice_bran_medlings_tapped.pth"
ONNX_MODEL_OUTPUT_LOCATION = ROOT / "models" / "onnx" / "rice_bran_medlings_tapped.onnx"

FINE_TUNE = True

# Frozen
EPOCHS = 3000
BATCH_SIZE = 10000

# Fine-tune
FINE_TUNE_EPOCHS = 12
FINE_TUNE_BATCH_SIZE = 12
FINE_TUNE_ENCODER_LR = 2e-4
FINE_TUNE_HEAD_LR = 1e-3

FINE_TUNE_WORKERS = 2
EMA_DECAY = 0.998

#################### EVALUATION AND EXPORT ####################
# Average every prediction over the 8 flips/quarter turns of the patches
FLIP_AVERAGE = True

# After training, re-light the held-out photos with fixed lamps (utils/augment.py LAMP_TESTS)
LAMP_CHECK = True


def check_config(is_notebook: bool = False):
    print("CHECK CONFIGURATION DETAILS:")
    print(f"RAW DATASET DIR: {RAW_DATASET_DIR}")
    print(f"TASK: {TASK}")
    print(f"MANIFEST FILENAME (same dir as this file): {MANIFEST_FILENAME}")
    print(f"PREPROCESSED DATASET DIR: {PREPROCESSED_DATASET_DIR}")
    print(f"PREPARE WORKERS: {PREPARE_WORKERS}")
    print(f"PTH MODEL OUTPUT: {PTH_MODEL_OUTPUT_LOCATION}")
    print(f"ONNX MODEL OUTPUT: {ONNX_MODEL_OUTPUT_LOCATION}")
    print(f"FINE TUNE: {FINE_TUNE}")
    if FINE_TUNE:
        print(f"FINE TUNE EPOCHS: {FINE_TUNE_EPOCHS}")
        print(f"FINE TUNE BATCH SIZE: {FINE_TUNE_BATCH_SIZE}")
        print(f"FINE TUNE LEARNING RATES: encoder {FINE_TUNE_ENCODER_LR}, head {FINE_TUNE_HEAD_LR}")
        print(f"FINE TUNE WORKERS: {FINE_TUNE_WORKERS}")
        print(f"EMA DECAY: {EMA_DECAY}")
    else:
        print(f"EPOCHS: {EPOCHS}")
        print(f"BATCH SIZE: {BATCH_SIZE}")
    print(f"FLIP AVERAGE: {FLIP_AVERAGE}")
    print(f"LAMP CHECK: {LAMP_CHECK}")
    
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