# Training the 3 models

This follows `backend/data/Disease Detection Model Workflow.docx (1).pdf`.
The commands below are run from the `ai-finalproject` folder.

| Stage | Model | Classes | Train / val / test images |
| --- | --- | --- | --- |
| 1. Leaf detection | own CNN, 3 conv blocks, sigmoid, Adam | leaf, not_leaf | 21,342 / 2,371 / 2,069 |
| 2. Healthy detection | own CNN, 4 conv blocks, sigmoid, Adam | diseased, healthy | 23,310 / 2,906 / 2,944 |
| 3. Disease detection | pre-trained EfficientNetB0, fine-tuned | 37 diseases | 58,247 / 5,978 / 5,996 |

Augmentation (all stages, done on the fly during training): rotation up to 40 degrees,
shift and zoom up to 20%, horizontal flip, shear.

## Steps

1. **Prepare the data** (on this computer, no TensorFlow needed):

   ```
   .venv\Scripts\python.exe backend\training\prepare_data.py --export
   ```

   This writes `backend/training/manifests/*.csv` (open with pandas) and
   `backend/training/datasets/stage1_leaf.zip`, `stage2_health.zip`, `stage3_disease.zip`.

2. **Upload** the 3 zips and `backend/training/leafcare_train.py` to a Google Drive folder
   named `leafcare`.

3. **Train** with `backend/training/train_in_colab.ipynb` in Google Colab (T4 GPU).

   Or train each model in its own notebook, with all of the model's code inside it
   (`backend/training/colab/`). Each one only needs its own zip in Drive `leafcare/`, so
   they can run at the same time in different Google accounts:

   | Notebook | Needs | Makes |
   | --- | --- | --- |
   | `model1_leaf_detection.ipynb` | `stage1_leaf.zip` | `leaf_detector.keras` |
   | `model2_health_detection.ipynb` | `stage2_health.zip` | `health_classifier.keras` |
   | `model3_disease_detection.ipynb` | `stage3_disease.zip` | `disease_classifier.keras` |

   Each notebook shows sample photos, augmentation, the model summary, training curves,
   the test report and confusion matrix, then downloads `<model>.zip`.

4. **Copy** the 6 files from Drive `leafcare/ml_models/` into `backend/ml_models/`, then run
   `python manage.py check_models`.

## What `prepare_data.py` fixes in the raw data

- **Labels.** Many Stage 3 folders do not name the crop (`Early_blight1`, `Early_blight2`).
  Each one is mapped to a `Crop___Disease` name in `DISEASE_LABELS`. Two pairs were the
  same disease from two sources and are merged: Corn common rust (2 folders), and
  Citrus greening (`Haunglongbing` and `Yellow_dragon_Disease`).
- **Copies across splits.** Many validation and test images were flipped or rotated copies
  of training images. That makes the scores look better than they really are. Every copy
  of a training photo is removed from validation and test (Stage 2: 2,185, Stage 3: 8,120).
  The Stage 2 test set is carved out of the training photos instead.
- **Tiny validation folders.** Some Stage 3 validation folders had only 5 to 20 images.
  Validation and test are pooled and split 50/50 for every class.
- **Unreadable files.** Files TensorFlow cannot read (webp, camera raw, ...) are skipped.
  Every image is saved as a 224x224 JPEG with the same resize the website uses.

## Results of each stage

Every stage saves its report in `ml_models/reports/<stage>_<model>/`: `metrics.json`
(test accuracy, macro F1, training time, ms per image), the training history and the
confusion matrix. The Colab notebook prints the accuracy of all 3 stages at the end.

## TensorFlow on this laptop

Windows Smart App Control blocks TensorFlow, so the website with the real models runs
inside WSL (Ubuntu). `wsl_setup_gpu.sh` installs TensorFlow there and checks the GPU.
