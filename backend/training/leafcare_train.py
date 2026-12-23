"""
Train the 3 LeafCare models, following "Disease Detection Model Workflow".
Run it in Google Colab with a GPU (TensorFlow does not support Python 3.14).

    python leafcare_train.py train --stage leaf                       # Stage 1
    python leafcare_train.py train --stage health                     # Stage 2
    python leafcare_train.py train --stage disease                    # Stage 3

Input : DATA_DIR/<stage folder>/{train,val,test}/<label>/*.jpg   (from prepare_data.py)
Output: OUT_DIR/<model>.keras + <model>_classes.json   -> copy to backend/ml_models/
        OUT_DIR/reports/<stage>_<arch>/   metrics.json, history.csv, confusion matrix

Workflow summary
  Stage 1  leaf vs not_leaf   own CNN: 3 conv blocks (+ L2, BatchNorm, pooling,
                              dropout), sigmoid score, Adam, augmentation
  Stage 2  healthy vs diseased  own CNN (4 conv blocks), sigmoid, Adam
  Stage 3  which disease       pre-trained EfficientNetB0, fine-tuned on our data
"""
import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

IMG_SIZE = (224, 224)      # must match LEAFCARE["IMG_SIZE"] in the backend
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------------
# Settings per stage
# ---------------------------------------------------------------------------
@dataclass
class StageConfig:
    name: str
    folder: str                # dataset folder made by prepare_data.py
    model_file: str            # names the backend expects (backend/ml_models/README.md)
    classes_file: str
    arch: str                  # model built by ModelFactory
    epochs: int
    fine_tune_epochs: int = 0  # only for pre-trained models
    batch_size: int = 32
    learning_rate: float = 1e-3


STAGES = {
    "leaf": StageConfig("leaf", "stage1_leaf", "leaf_detector.keras",
                        "leaf_detector_classes.json", "leaf_cnn", epochs=20),
    "health": StageConfig("health", "stage2_health", "health_classifier.keras",
                          "health_classifier_classes.json", "health_cnn", epochs=25),
    "disease": StageConfig("disease", "stage3_disease", "disease_classifier.keras",
                           "disease_classifier_classes.json", "efficientnet",
                           epochs=8, fine_tune_epochs=8),
}


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------
class GpuSetup:
    @staticmethod
    def configure(mixed_precision: bool):
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            # take GPU memory step by step instead of all at once (small GPUs)
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU:", [g.name for g in gpus] or "none, training on CPU")
        if mixed_precision and gpus:
            keras.mixed_precision.set_global_policy("mixed_float16")
            print("Mixed precision: on")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class DatasetLoader:
    """Loads train/val/test folders. Labels come from folder names (A-Z order)."""

    def __init__(self, stage_dir: Path, batch_size: int):
        self.stage_dir = Path(stage_dir)
        self.batch_size = batch_size
        if not (self.stage_dir / "train").is_dir():
            raise FileNotFoundError(f"No train folder in {self.stage_dir}. Run prepare_data.py --export first.")
        self.class_names = sorted(p.name for p in (self.stage_dir / "train").iterdir() if p.is_dir())

    @property
    def binary(self) -> bool:
        return len(self.class_names) == 2

    def load(self, split: str, shuffle: bool, augment: bool = False) -> tf.data.Dataset:
        ds = keras.utils.image_dataset_from_directory(
            str(self.stage_dir / split),
            class_names=self.class_names,           # same order for every split
            label_mode="binary" if self.binary else "int",
            image_size=IMG_SIZE,
            batch_size=self.batch_size,
            shuffle=shuffle,
            seed=SEED,
        )
        if augment:
            # on the CPU while the GPU trains on the previous batch: faster on a
            # small GPU (MX450) than running augmentation on the GPU (measured)
            augmenter = Augmenter()
            ds = ds.map(lambda x, y: (augmenter(x), y), num_parallel_calls=AUTOTUNE)
        return ds.prefetch(AUTOTUNE)

    def class_weights(self) -> dict:
        """Bigger weight for classes with fewer photos."""
        counts = np.array([
            sum(1 for _ in (self.stage_dir / "train" / name).iterdir()) for name in self.class_names
        ], dtype=float)
        weights = counts.sum() / (len(counts) * counts)
        return {i: float(w) for i, w in enumerate(weights)}


class Augmenter:
    """
    Workflow: rotation up to 40 deg, shift and zoom up to 20%, horizontal flip, shear.
    Applied to training batches in the data pipeline, not inside the model: the saved
    model then has no augmentation layers (Keras cannot reload a saved RandomShear).
    """

    def __init__(self):
        f32 = {"dtype": "float32"}            # stay float32 even with mixed precision
        steps = [
            layers.RandomFlip("horizontal", **f32),
            layers.RandomRotation(40 / 360, **f32),
            layers.RandomTranslation(0.2, 0.2, **f32),
            layers.RandomZoom(0.2, **f32),
        ]
        try:                                    # RandomShear exists in newer Keras only
            steps.append(layers.RandomShear(x_factor=0.2, y_factor=0.2, **f32))
        except (AttributeError, TypeError):
            print("Note: this Keras has no RandomShear layer, training without shear.")
        self.pipeline = keras.Sequential(steps, name="augmentation")

    def __call__(self, images):
        return self.pipeline(images, training=True)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class ModelFactory:
    """
    Every model takes a 224x224x3 image with values 0-255. Scaling is a layer
    inside the model, so the backend sends raw pixels.
    """

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.binary = num_classes == 2

    def build(self, arch: str, imagenet: bool = True) -> tuple:
        """(model, pre-trained base or None)"""
        if arch == "efficientnet":
            return self.pretrained(imagenet)
        return getattr(self, arch)(), None

    # ----- shared parts -----
    def output_layer(self):
        # float32 output keeps the scores exact when training with mixed precision
        if self.binary:
            return layers.Dense(1, activation="sigmoid", dtype="float32", name="score")
        return layers.Dense(self.num_classes, activation="softmax", dtype="float32", name="probabilities")

    def compile(self, model, learning_rate: float):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss="binary_crossentropy" if self.binary else "sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    # ----- own CNNs (Stage 1, Stage 2, and the baseline for Stage 3) -----
    def conv_cnn(self, filters: tuple, name: str, dense_units: int = 128) -> keras.Model:
        inputs = keras.Input(shape=IMG_SIZE + (3,), name="image")
        x = layers.Rescaling(1.0 / 255, name="rescale")(inputs)
        for i, f in enumerate(filters, start=1):
            last = i == len(filters)
            # feature detection: conv + L2 regularization + batch normalization
            x = layers.Conv2D(f, 3, padding="same", use_bias=False,
                              kernel_regularizer=regularizers.l2(1e-4), name=f"conv{i}")(x)
            x = layers.BatchNormalization(name=f"bn{i}")(x)
            # "last_conv" = the feature map Grad-CAM will use later
            x = layers.Activation("relu", name="last_conv" if last else f"relu{i}")(x)
            # feature pooling
            x = layers.MaxPooling2D(name=f"pool{i}")(x)
            x = layers.Dropout(0.2, name=f"drop{i}")(x)
        # classification layers
        x = layers.GlobalAveragePooling2D(name="gap")(x)
        x = layers.Dense(dense_units, activation="relu",
                         kernel_regularizer=regularizers.l2(1e-4), name="dense")(x)
        x = layers.Dropout(0.5, name="drop_dense")(x)
        outputs = self.output_layer()(x)
        return keras.Model(inputs, outputs, name=name)

    def leaf_cnn(self):
        return self.conv_cnn((32, 64, 128), "leaf_cnn")              # "three filters ... at different depths"

    def health_cnn(self):
        return self.conv_cnn((32, 64, 128, 256), "health_cnn", 256)  # one more block: disease marks are small

    # ----- pre-trained model (Stage 3) -----
    def pretrained(self, imagenet: bool = True) -> tuple:
        """EfficientNetB0 trained on ImageNet; it scales 0-255 pixels itself."""
        inputs = keras.Input(shape=IMG_SIZE + (3,), name="image")
        base = keras.applications.EfficientNetB0(include_top=False, input_shape=IMG_SIZE + (3,),
                                                 weights="imagenet" if imagenet else None)
        base.trainable = False
        x = base(inputs, training=False)  # keep BatchNorm in inference mode, also when fine-tuning
        x = layers.GlobalAveragePooling2D(name="gap")(x)
        x = layers.Dropout(0.3, name="drop")(x)
        outputs = self.output_layer()(x)
        return keras.Model(inputs, outputs, name="efficientnet"), base

    @staticmethod
    def unfreeze_top(base: keras.Model, n_layers: int = 40):
        base.trainable = True
        for layer in base.layers[:-n_layers]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False


# ---------------------------------------------------------------------------
# Training + evaluation
# ---------------------------------------------------------------------------
class Evaluator:
    """Test-set scores, confusion matrix and speed, saved for the report."""

    def __init__(self, model, class_names: list, binary: bool):
        self.model = model
        self.class_names = class_names
        self.binary = binary

    def predict(self, ds) -> tuple:
        y_true, y_pred = [], []
        for images, labels in ds:
            probs = self.model.predict(images, verbose=0)
            if self.binary:
                y_pred.extend((probs[:, 0] >= 0.5).astype(int))
                y_true.extend(labels.numpy()[:, 0].astype(int))
            else:
                y_pred.extend(np.argmax(probs, axis=1))
                y_true.extend(labels.numpy().astype(int))
        return np.array(y_true), np.array(y_pred)

    def ms_per_image(self, n: int = 50) -> float:
        image = np.random.uniform(0, 255, (1,) + IMG_SIZE + (3,)).astype("float32")
        self.model.predict(image, verbose=0)                      # warm-up
        start = time.perf_counter()
        for _ in range(n):
            self.model.predict(image, verbose=0)
        return (time.perf_counter() - start) / n * 1000

    def run(self, test_ds, out_dir: Path) -> dict:
        from sklearn.metrics import classification_report, confusion_matrix

        y_true, y_pred = self.predict(test_ds)
        report = classification_report(y_true, y_pred, labels=range(len(self.class_names)),
                                       target_names=self.class_names, output_dict=True, zero_division=0)
        (out_dir / "classification_report.txt").write_text(
            classification_report(y_true, y_pred, labels=range(len(self.class_names)),
                                  target_names=self.class_names, zero_division=0)
        )
        matrix = confusion_matrix(y_true, y_pred, labels=range(len(self.class_names)))
        np.savetxt(out_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
        self.plot_confusion(matrix, out_dir / "confusion_matrix.png")
        return {
            "test_accuracy": round(report["accuracy"], 4),
            "test_macro_f1": round(report["macro avg"]["f1-score"], 4),
            "test_images": int(len(y_true)),
            "ms_per_image": round(self.ms_per_image(), 1),
        }

    def plot_confusion(self, matrix, path: Path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(self.class_names)
        size = max(5, n * 0.35)
        fig, ax = plt.subplots(figsize=(size + 2, size))
        norm = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
        ax.set_xticks(range(n), self.class_names, rotation=90, fontsize=7)
        ax.set_yticks(range(n), self.class_names, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        if n <= 10:
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=9,
                            color="white" if norm[i, j] > 0.5 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)


class StageTrainer:
    def __init__(self, stage: StageConfig, data_dir: Path, out_dir: Path,
                 epochs: int | None = None, batch_size: int | None = None,
                 fine_tune_epochs: int | None = None, verbose: int = 1):
        self.stage = stage
        self.arch = stage.arch
        self.data = DatasetLoader(Path(data_dir) / stage.folder, batch_size or stage.batch_size)
        self.out_dir = Path(out_dir)
        self.run_dir = self.out_dir / "reports" / f"{stage.name}_{self.arch}"
        self.epochs = epochs or stage.epochs
        self.fine_tune_epochs = stage.fine_tune_epochs if fine_tune_epochs is None else fine_tune_epochs
        self.verbose = verbose

    def callbacks(self, phase: str) -> list:
        return [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
            keras.callbacks.CSVLogger(str(self.run_dir / f"history_{phase}.csv")),
        ]

    def run(self) -> dict:
        tf.keras.utils.set_random_seed(SEED)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        names = self.data.class_names
        print(f"\n### {self.stage.name} | {self.arch} | {len(names)} classes: {names}")

        train_ds = self.data.load("train", shuffle=True, augment=True)
        val_ds = self.data.load("val", shuffle=False)
        test_ds = self.data.load("test", shuffle=False)
        weights = self.data.class_weights()

        factory = ModelFactory(len(names))
        start = time.time()
        model, base = factory.build(self.arch)
        factory.compile(model, self.stage.learning_rate)
        model.fit(train_ds, validation_data=val_ds, epochs=self.epochs, verbose=self.verbose,
                  class_weight=weights, callbacks=self.callbacks("train"))
        if base is not None and self.fine_tune_epochs:
            print("Fine-tuning the top layers of the pre-trained model ...")
            factory.unfreeze_top(base)
            factory.compile(model, 1e-5)
            model.fit(train_ds, validation_data=val_ds, epochs=self.fine_tune_epochs, verbose=self.verbose,
                      class_weight=weights, callbacks=self.callbacks("finetune"))
        train_minutes = (time.time() - start) / 60

        model = self.float32_copy(model, factory)
        model_path = self.run_dir / "model.keras"
        model.save(str(model_path))
        (self.run_dir / "classes.json").write_text(json.dumps(names, indent=2))
        self.check_reload(model, model_path)

        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        metrics = {
            "stage": self.stage.name,
            "arch": self.arch,
            "classes": len(names),
            "params": int(model.count_params()),
            "train_minutes": round(train_minutes, 1),
            "val_accuracy": round(float(val_acc), 4),
            **Evaluator(model, names, self.data.binary).run(test_ds, self.run_dir),
        }
        (self.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps(metrics, indent=2))

        # copy with the names the backend expects
        shutil.copy(model_path, self.out_dir / self.stage.model_file)
        shutil.copy(self.run_dir / "classes.json", self.out_dir / self.stage.classes_file)
        print(f"Saved {self.stage.model_file} + {self.stage.classes_file} in {self.out_dir}")
        return metrics

    def float32_copy(self, model, factory: ModelFactory):
        """
        After mixed-precision training, rebuild the same model in plain float32 and
        copy the weights over: the website runs it on a CPU, where float16 is slow.
        """
        if keras.mixed_precision.global_policy().name == "float32":
            return model
        keras.mixed_precision.set_global_policy("float32")
        # imagenet=True on purpose: with ImageNet weights EfficientNet adds an extra
        # Rescaling layer, so the copy must be built the same way (weights are replaced)
        copy, _ = factory.build(self.arch)
        copy.set_weights(model.get_weights())
        factory.compile(copy, self.stage.learning_rate)
        return copy

    @staticmethod
    def check_reload(model, path: Path):
        """Make sure the saved file loads and gives the same answer (what the backend does)."""
        sample = np.random.uniform(0, 255, (2,) + IMG_SIZE + (3,)).astype("float32")
        reloaded = keras.models.load_model(str(path))
        if not np.allclose(model.predict(sample, verbose=0), reloaded.predict(sample, verbose=0), atol=1e-4):
            raise RuntimeError(f"{path} gives different results after reloading")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train"])
    parser.add_argument("--stage", choices=list(STAGES), required=True)
    parser.add_argument("--data", default="datasets", help="folder with stage1_leaf/, stage2_health/, stage3_disease/")
    parser.add_argument("--out", default="ml_models", help="where models and reports are saved")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    parser.add_argument("--fine-tune-epochs", type=int, help="override the fine-tuning epochs (Stage 3)")
    parser.add_argument("--verbose", type=int, default=1, choices=[1, 2],
                        help="2 = one line per epoch instead of a progress bar (for notebooks)")
    parser.add_argument("--batch-size", type=int, help="smaller for small GPUs (default 32)")
    parser.add_argument("--mixed-precision", action="store_true",
                        help="float16 maths: less GPU memory (good for a 2 GB GPU)")
    args = parser.parse_args(argv)

    GpuSetup.configure(args.mixed_precision)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    StageTrainer(STAGES[args.stage], args.data, args.out, args.epochs, batch_size=args.batch_size,
                 fine_tune_epochs=args.fine_tune_epochs, verbose=args.verbose).run()


if __name__ == "__main__":
    main()
