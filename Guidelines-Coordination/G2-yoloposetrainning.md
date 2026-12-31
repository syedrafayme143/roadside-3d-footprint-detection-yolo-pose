[Brief remarks or important information for running the training to be added]

# Environment Setup & Project Structure

## Environment Setup

> Note: These commands were already executed on `dumbledore`. No need to rerun.

```bash
conda create -n ultra python=3.10

pip install git+https://github.com/ultralytics/ultralytics@ndjson-local
# TODO: replace with:
# pip install ultralytics  (after PR is merged)

pip install comet_ml torch torchvision
```

---

## Project Structure

### Datasets/

Acts as raw data storage.

- Contains datasets downloaded to the server
- May include dataset filtering logic
- Must NOT contain any other logic

Example:
```
Datasets/
├── zod/
├── lumpi/
```

---

### training/

Contains training-related scripts.

- Entry point: `train.py`
- Holds training configuration

Run training:
```bash
python training/train.py
```

---

### virtual_datasets/

Represents a composed dataset used for training.

Structure:
```
virtual_datasets/
├── images/
│   ├── train/
│   └── val/
├── labels/                  # auto-generated
├── yolopose_3d.yaml        # auto-generated
├── yolopose_3d.ndjson      # main annotations file
```

Rules:

- Your converter must:
  - Create symlinks in:
    - `images/train`
    - `images/val`
  - Symlink name must match the original image filename

- The following are auto-generated during training:
  - `labels/`
  - `yolopose_3d.yaml`

---

## NDJSON Annotations

### yolopose_3d.ndjson

Main annotations file.

- Each line represents one annotated image
- Your task:
  - Implement a script that appends dataset-specific annotation lines into this file

---

## Converter Module

Located in: `converter/`

Contains both general and dataset-specific logic.

### Structure

```
converter/
├── config.py
├── header_builder.py
├── converter.py
├── zod_formatting/
│   ├── config_zod.py
│   ├── pose.py
│   └── dataset.py
```

---

### converter/config.py

- Defines:
  - Path to virtual dataset
  - List of classes used in the composed dataset

> Class list is subject to discussion.

---

### converter/header_builder.py

- Builds the first line of the NDJSON file
- Defines keypoint order via:
  - `kpt_names`

---

### converter/converter.py

Main entry point for dataset conversion.

Responsibilities:

- Create NDJSON file
- Create image symlinks
- Integrate dataset-specific converters

---

### Dataset-Specific (example: ZOD)

#### config_zod.py

- Maps:
  - Global class names → dataset-specific class names

---

#### pose.py

- Handles:
  - Conversion of a single pose annotation

---

#### dataset.py

- Contains dataset builder class

Responsibilities:

- Iterates through dataset
- Creates symlinks
- Writes annotation lines into NDJSON file

---

## Training

Run:

```bash
python training/train.py
```

- All training configuration is defined inside `train.py`
