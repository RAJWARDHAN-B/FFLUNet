import os
import glob
import shutil
import json
import kagglehub
import nibabel as nib
import numpy as np
from tqdm import tqdm

# Setup workspace
workspace = "/content/nnunet_workspace" # Update this path if running outside colab
os.environ["nnUNet_raw"] = os.path.join(workspace, "nnUNet_raw")
os.environ["nnUNet_preprocessed"] = os.path.join(workspace, "nnUNet_preprocessed")
os.environ["nnUNet_results"] = os.path.join(workspace, "nnUNet_results")

# Ensure required packages
os.system("pip install -q nnunetv2 SimpleITK nibabel")

# Download Dataset
path = kagglehub.dataset_download("awsaf49/brats20-dataset-training-validation")
brats_path = os.path.join(path, "BraTS2020_TrainingData", "MICCAI_BraTS2020_TrainingData")

patients = sorted(glob.glob(os.path.join(brats_path, "BraTS20_*")))
patients = [p for p in patients if os.path.exists(os.path.join(p, f"{os.path.basename(p)}_seg.nii"))]
print(f"Total valid patients found: {len(patients)}")

# Setup Dataset directories
dataset_name = "Dataset001_BraTS"
base = os.path.join(os.environ["nnUNet_raw"], dataset_name)
imagesTr = os.path.join(base, "imagesTr")
labelsTr = os.path.join(base, "labelsTr")

shutil.rmtree(base, ignore_errors=True)
os.makedirs(imagesTr, exist_ok=True)
os.makedirs(labelsTr, exist_ok=True)

valid_cases = 0
skipped = []

print("Processing dataset...")
for p in tqdm(patients):
    patient_id = os.path.basename(p)
    flair = os.path.join(p, f"{patient_id}_flair.nii")
    t1 = os.path.join(p, f"{patient_id}_t1.nii")
    t1ce = os.path.join(p, f"{patient_id}_t1ce.nii")
    t2 = os.path.join(p, f"{patient_id}_t2.nii")
    seg = os.path.join(p, f"{patient_id}_seg.nii")

    files = [flair, t1, t1ce, t2, seg]
    if not all(os.path.exists(f) for f in files):
        skipped.append(patient_id)
        continue

    case_id = f"BraTS_{valid_cases:03d}"

    shutil.copy(flair, os.path.join(imagesTr, f"{case_id}_0000.nii.gz"))
    shutil.copy(t1, os.path.join(imagesTr, f"{case_id}_0001.nii.gz"))
    shutil.copy(t1ce, os.path.join(imagesTr, f"{case_id}_0002.nii.gz"))
    shutil.copy(t2, os.path.join(imagesTr, f"{case_id}_0003.nii.gz"))

    # Load segmentation, remap 4 -> 3
    img = nib.load(seg)
    mask = img.get_fdata()
    mask = np.where(mask == 4, 3, mask).astype(np.uint8)
    corrected = nib.Nifti1Image(mask, img.affine, img.header)
    nib.save(corrected, os.path.join(labelsTr, f"{case_id}.nii.gz"))

    valid_cases += 1

print(f"Valid: {valid_cases}, Skipped: {len(skipped)}")

# Create dataset.json
dataset_json = {
    "name": "BraTS",
    "channel_names": {"0": "FLAIR", "1": "T1", "2": "T1ce", "3": "T2"},
    "labels": {"background": 0, "necrotic": 1, "edema": 2, "enhancing": 3},
    "numTraining": valid_cases,
    "file_ending": ".nii.gz"
}

with open(os.path.join(base, "dataset.json"), "w") as f:
    json.dump(dataset_json, f, indent=4)
print("dataset.json created")

# Preprocess and Train
os.system("nnUNetv2_plan_and_preprocess -d 1 --verify_dataset_integrity")
os.system("nnUNetv2_train 1 3d_fullres 0 -tr nnUNetTrainer_FFLUNetDS")
