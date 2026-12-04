# Trained models go here

Train them with `training/train_in_colab.ipynb` (see `training/README.md`, both in `backend/`), then put
these 6 files in this folder:

| Step | Model file | Class names file | Classes |
| --- | --- | --- | --- |
| 1. Leaf or not | `leaf_detector.keras` | `leaf_detector_classes.json` | `["leaf", "not_leaf"]` |
| 2. Healthy or not | `health_classifier.keras` | `health_classifier_classes.json` | `["diseased", "healthy"]` |
| 3. Which disease | `disease_classifier.keras` | `disease_classifier_classes.json` | 37 names like `"Tomato___Early_blight"` |

Rules so the backend can use them:

- Input: a 224 x 224 RGB image with pixel values 0-255. Scaling and
  augmentation are layers **inside** the model.
- The class names file lists the classes in the same order the model outputs them
  (the training script saves it for you).
- The yes/no models use 1 sigmoid output (= probability of the second class).
  2 softmax outputs also work.
- Disease class names use the form `Crop___Disease_name`, the same as the labels in the
  `Disease` table (`detection/disease_data.py`, editable in the admin panel).

If a model file is missing, that step runs in **demo mode** with fake answers.
Check what is loaded with:

```
python manage.py check_models
```

File names and limits can be changed in `leafcare/settings.py` under `LEAFCARE`.
