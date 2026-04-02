# BraTS 2020 Model Notebooks

Use this repo to:

- preprocess BraTS 2020
- recreate our train / val / test split used by the notebooks
- run the saved best checkpoints on the held-out test split

The public BraTS 2020 validation bundle is unlabeled, so the quantitative numbers here come from a held-out split taken from the public labeled training set.

## Environment

This was run in a Python 3.10 environment.

Main packages used by the notebooks:

- `python 3.10`
- `jupyter`
- `numpy`
- `pandas`
- `matplotlib`
- `nibabel`
- `SimpleITK`
- `tqdm`
- `IPython`
- `torch`

The nnU-Net notebooks also need:

- `nnunetv2`
- a local editable nnU-Net source tree at `vendor/nnUNet_mednextv2`

The custom EfficientMedNeXt notebook does not need the vendor tree.

Basic setup:

```bash
conda create -n CNN_Seg python=3.10 -y
conda activate CNN_Seg
pip install jupyter numpy pandas matplotlib nibabel SimpleITK tqdm ipython
pip install torch
pip install nnunetv2
```

## Vendor Tree

The three nnU-Net notebooks check for:

- `vendor/nnUNet_mednextv2`

Basic setup:

```bash
mkdir -p vendor
git clone https://github.com/MIC-DKFZ/nnUNet.git vendor/nnUNet_mednextv2
pip install -e vendor/nnUNet_mednextv2
```

Important:

- this trimed repo does not include that vendor tree
- cloning plain upstream nnU-Net is not enough for an exact rerun
- the custom trainer and architecture files used in the working setup also need to be restored there

Those custom files were:

- `nnunetv2/training/nnUNetTrainer/variants/network_architecture/mednextv1_architecture.py`
- `nnunetv2/training/nnUNetTrainer/variants/network_architecture/mednextv2_architecture.py`
- `nnunetv2/training/nnUNetTrainer/variants/network_architecture/efficientmednext_mednextv2_hybrid_architecture.py`
- `nnunetv2/training/nnUNetTrainer/variants/network_architecture/nnUNetTrainerMedNeXtV1.py`
- `nnunetv2/training/nnUNetTrainer/variants/network_architecture/nnUNetTrainerMedNeXtV2.py`
- `nnunetv2/training/nnUNetTrainer/variants/network_architecture/nnUNetTrainerEfficientMedNeXtMedNeXtV2Hybrid.py`

## BraTS 2020 Data Layout

Download the official BraTS 2020 data and place it like this:

```text
data/
  BraTS2020_TrainingData/
    MICCAI_BraTS2020_TrainingData/
      BraTS20_Training_001/
      BraTS20_Training_002/
      ...
  BraTS2020_ValidationData/
    MICCAI_BraTS2020_ValidationData/
      BraTS20_Validation_001/
      BraTS20_Validation_002/
      ...
```

The notebooks search for the project root by looking for `data/BraTS2020_TrainingData`.

## Preprocessing

Notebook:

- `notebooks/brats2020_preprocessing.ipynb`

Main output:

- `data/BraTS2020_Preprocessed_N4ZScore`

Run these sections:

1. `Preprocessing`
2. `Inventory`
3. `Helpers`
4. `Run`

Defaults for the run cell:

```python
RUN_PREPROCESS_TRAINING = True
RUN_PREPROCESS_VALIDATION = True
```

## Split Used By The Model Notebooks

All model notebooks in this repo use the same split logic.

Final split:

- `train = 70%`
- `val = 10%`
- `test = 20%`

How it is made:

- outer split: `80 / 20`
- inner split on the remaining `80%`: `87.5 / 12.5` (`70 / 10 / 20` in total)
- seed: `42`

For the `369` public labeled BraTS 2020 training cases, that gives:

- `train = 256`
- `val = 38`
- `test = 75`

The held-out `test` split is fixed and matches the older held-out split used earlier in the project.

## Saved Best Checkpoints

Saved best checkpoints:

- `saved_best_checkpoints/best_mednextv1_nnunet3d_region.pth`
- `saved_best_checkpoints/best_mednextv2_nnunet3d_region.pth`
- `saved_best_checkpoints/best_efficientmednext_mednextv2_hybrid_nnunet3d_region.pth`
- `saved_best_checkpoints/best_efficientmednext3d_region.pt`

The notebooks are already wired to use these files during evaluation.

## Running Test-Set Evaluation

### MedNeXt v1

Notebook:

- `notebooks/nnunetv2_mednextv1_3d_region_segmentation.ipynb`

Run sections in order:

1. `Setup Check`
2. `Split`
3. `Export`
4. `Plan and Preprocess`
5. `Train` with training turned off
6. `Test Eval`

To evaluate from the saved checkpoint:

```python
# Train
RUN_TRAINING = False

# Export
RUN_DATASET_EXPORT = True

# Plan and Preprocess
RUN_PLAN_AND_PREPROCESS = True

# Test Eval
RUN_BEST_CHECKPOINT_PREDICTION = True
COMPUTE_VALSET_AVERAGE_METRICS = True
```

### MedNeXt v2

Notebook:

- `notebooks/mednextv2_3d_region_segmentation.ipynb`

Run sections in order:

1. `Setup Check`
2. `Split`
3. `Export`
4. `Plan and Preprocess`
5. `Train` with training turned off
6. `Test Eval`

To evaluate from the saved checkpoint:

```python
# Train
RUN_TRAINING = False

# Export
RUN_DATASET_EXPORT = True

# Plan and Preprocess
RUN_PLAN_AND_PREPROCESS = True

# Test Eval
RUN_BEST_CHECKPOINT_PREDICTION = True
COMPUTE_VALSET_AVERAGE_METRICS = True
```

### EfficientMedNext

Notebook:

- `notebooks/efficientmednext3d_region_segmentation.ipynb`

Run sections in order:

1. `Setup Check`
2. `Split`
3. `Data`
4. `Model`
5. `Metrics`
6. `Train` with training turned off
7. `Test Eval`

To evaluate from the saved checkpoint:

```python
# Train
RUN_TRAINING = False

# Test Eval
RUN_BEST_CHECKPOINT_EVAL = True
COMPUTE_VALSET_AVERAGE_METRICS = True
```

This notebook does not use the nnU-Net vendor tree.

### EfficientMedNeXt + MedNeXt v2 Hybrid

Notebook:

- `notebooks/nnunetv2_efficientmednext_mednextv2_hybrid_3d_region_segmentation.ipynb`

Run sections in order:

1. `Setup Check`
2. `Split`
3. `Export`
4. `Plan and Preprocess`
5. `Train` with training turned off
6. `Test Eval`

To evaluate from the saved checkpoint:

```python
# Train
RUN_TRAINING = False

# Export
RUN_DATASET_EXPORT = True

# Plan and Preprocess
RUN_PLAN_AND_PREPROCESS = True

# Test Eval
RUN_BEST_CHECKPOINT_PREDICTION = True
COMPUTE_VALSET_AVERAGE_METRICS = True
```

## Public BraTS Validation Bundle

The public BraTS 2020 validation bundle is unlabeld.

So:

- it can be used for prediction and visualization
- it cannot be used for local Dice scoring

The hybrid notebook has a separate `Official Validation Inference` section for that path.

## Notes

- the nnU-Net noteboks assume the processed dataset name is `BraTS2020_Preprocessed_N4ZScore`
- the saved checkpoints are meant for evaluation, not retraining
- if the nnU-Net notebooks cannot find the vendor tree or the custom trainer classes, the setup check will fail
