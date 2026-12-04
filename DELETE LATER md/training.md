# `training/`: datasets and model training

[← back to index](README.md)

A standalone Python project (`clean-sweep-data`, managed with `uv`, Python ≥ 3.10). It needs no
ROS. It builds two datasets from public sources with no manual labelling, then trains, evaluates
and exports the two perception models.

1. **Detector dataset** (`data/detector`): YOLO format with **one class, `litter`**. Every kept box
   from every source goes into it. The README cites detect-waste, where one-class detection beat
   per-type detection (61 vs. 19 AP@0.5 on TACO).
2. **Classifier dataset** (`data/classifier`): an ImageFolder of crops labelled
   `bottle / can / cup / paper / other`.

## Top-level files

| File | Purpose |
|---|---|
| `README.md` | Setup, download table, build steps, GPU and Kaggle training, results tables |
| `pyproject.toml` | Deps: `numpy`, `pillow`, `pyyaml`. Extra `train`: `ultralytics>=8.4,<8.5`, `openvino`, `nncf`. Dev group: `pytest`. Defines 6 CLI scripts (below). |
| `uv.lock` | Locked dependency versions |
| `datasets.yaml` | Which sources to use and how each source's categories map to targets |
| `configs/detector.yaml` | Ultralytics training settings: `yolo26n.pt`, 150 epochs, patience 30, imgsz 640, `batch: -1` (auto), augmentation (degrees 10, perspective, scale 0.6, hsv_v 0.5, mixup 0.1) to bridge outdoor phone photos and the indoor head-camera view |
| `configs/classifier.yaml` | `yolo26n-cls.pt`, 60 epochs, patience 15, imgsz 224, batch 64 |

### CLI scripts (`uv run <name>`)

| Command | Module |
|---|---|
| `download-taco` | `download_taco.py` |
| `download-coco-negatives` | `download_coco_negatives.py` |
| `download-trashnet` | `download_trashnet.py` |
| `build-detector-dataset` | `build_detector.py` |
| `build-classifier-dataset` | `build_classifier.py` |
| `evaluate-detector` | `evaluate_detector.py` |

## `datasets.yaml`

- `classes: [bottle, can, cup, paper, other]`. Must match perception's `labels.py`; a test checks this.
- `split: {val: 0.1, test: 0.1}`.
- Each source maps its categories to a **class** (detector box and classifier crop), **`litter`**
  (detector only, type unknown) or **`ignore`** (dropped). `default` covers unlisted categories;
  with no default, an unlisted category is an error.

| Source | Format | Use | Notable mapping |
|---|---|---|---|
| `taco` | coco | detector + classifier | ~60 categories mapped to bottle, can, cup or paper; default `other`; cigarettes, caps, straws, glass, batteries, food and shoes ignored |
| `indoor_waste` | labelme | detector + classifier | `paper` → paper, `plastic` → litter, `cap` and `shell` ignored |
| `drinking_waste` | yolo | detector + classifier | AluCan → can; Glass, HDPEM and PET → bottle (folder and class order are marked "VERIFY") |
| `coco_negatives` | negatives | detector backgrounds | no boxes |
| `trashnet` | folders | classifier only | metal → can, paper → paper, cardboard and trash → other, plastic and glass ignored |

Sources whose `root` is missing are skipped with a warning.

## `clean_sweep_data/` modules

| Module | What it does |
|---|---|
| `config.py` | `LITTER`/`IGNORE` constants, `CategoryMapping` (checks targets; `resolve()`), `SourceConfig` (with `path(key)`), `BuildConfig`, and `load_config()`, which checks formats per section (`coco, yolo, voc, labelme, negatives` for detector sources, `folders` for classifier sources) and rejects duplicate names |
| `records.py` | `Box` (with target), `ImageRecord` (key `"<source>__<relative path>"`), `clip_box`, `image_size` (EXIF-aware, as Ultralytics reads it), `open_upright`, `same_aspect` (allows resizing, not rotation) |
| `adapters.py` | One reader per format: `read_coco` (several annotation files), `read_yolo` (skips images without labels rather than treating them as negatives), `read_voc`, `read_labelme` (box from shape points; only the file name of `imagePath` is used), `read_negatives`, `read_folders` (whole-image box). Each applies the source's mapping. |
| `pipeline.py` | `SourceStats`; `assign_split()` (deterministic SHA-1 hash of the key, so splits are stable and all crops from an image share its split); `valid_records()` (skips missing images and aspect mismatches, and counts them); `prepare_output_dir()` (only wipes a directory that has its `.clean_sweep_dataset` marker); `place_image()` (symlink or copy); `write_report()` (`report.json` and a printed table) |
| `build_detector.py` | Writes `images/<split>/` and `labels/<split>/` (all boxes as class 0) and `data.yaml`. `--copy` makes real files instead of symlinks (needed for Kaggle upload). |
| `build_classifier.py` | Crops boxes whose target is a class (skipping `litter`), padded by `--pad 0.1`, dropping crops under `--min-size 32` px. Output is `<split>/<class>/<key>_<i>.jpg`. |
| `download.py` | `fetch()` (atomic `.part` write, retries, skips existing files), `fetch_many()` (thread pool with progress), `extract_zip()` (rejects path traversal and skips `__MACOSX/`) |
| `download_taco.py` | Downloads the official and unofficial annotations, then images: 640 px Flickr thumbnails by default, or the originals (shrunk to 1280 px) when there is no thumbnail. `match_annotation_frame()` rewrites each image without EXIF, in whichever orientation its annotations used. |
| `download_coco_negatives.py` | Picks up to 1500 COCO val2017 images that show an indoor category (chair, couch, sink, ...) and **no** litter-like category (bottle, cup, food, cutlery). Caches the selection in `selected_images.json`. |
| `download_trashnet.py` | Downloads and extracts `dataset-resized.zip` (~43 MB) |
| `detection_metrics.py` | No ML deps: `iou_matrix`, greedy `match` (highest score first, each ground truth once), all-point `average_precision`, and `DetectionStats` (`add_image`, `at_threshold`, `ap50`, false alarms on negative images) |
| `evaluate_detector.py` | Predicts at conf 0.01 on a split and reports AP50, precision and recall at `--conf 0.35`, and false alarms on clean images, per source (from the file-name prefix) and overall. `--prompts` runs a zero-shot YOLOE model for comparison. `--limit N` samples evenly. |

Indoor Waste and Drinking Waste are downloaded by hand (see the README for the exact `curl`
commands).

## `kaggle/`: free T4 GPU training

| File | Purpose |
|---|---|
| `kernel-metadata.json` | Private script kernel `audrey518/clean-sweep-train`, GPU (T4) and internet on, with datasets `clean-sweep-litter` (built data) and `clean-sweep-code` attached |
| `push.sh` | Stages `clean_sweep_data/` and `configs/` into `data/kaggle_code`, creates or versions the code dataset, waits until both datasets are `ready`, then runs `kaggle kernels push` |
| `train.py` | Runs on Kaggle. Checks that a GPU and internet are available (both need a phone-verified account), pip-installs `ultralytics==8.4.208`, then for each entry in `DETECTOR_RUNS` (`detector_all`, `detector_no_indoor`) writes image-list `data.yaml` files, trains with `cache=ram`, evaluates and exports INT8. Validation (which picks best.pt) uses only TACO and COCO, because the easy Indoor Waste images would otherwise dominate it. `TRAIN_CLASSIFIER = False`, since the current classifier is already trained. |

To use your own account, replace `audrey518` with your Kaggle username in both files.

## Results (from `training/README.md`)

| Detector | TACO AP50 | TACO P | TACO R | Indoor Waste AP50 | IW R | COCO false alarms |
|---|---|---|---|---|---|---|
| **`detector_all`** (shipped) | 0.507 | 0.70 | 0.43 | 0.98 | 0.96 | 0/75 |
| `detector_no_indoor` | 0.469 | 0.69 | 0.41 | 0.18 | 0.12 | 0/75 |
| all sources, best.pt on all val | 0.487 | 0.70 | 0.42 | 0.99 | 0.97 | 0/75 |
| 12-epoch Mac baseline | 0.525 | 0.79 | 0.35 | 0.19 | 0.07 | 0/75 |
| Zero-shot YOLOE-26s | 0.250 | 0.81 | 0.035 | - | - | 2/75 |

Classifier: test top-1 accuracy is 0.77 (0.64 before Indoor Waste was added). Cups are the weakest
class. Predictions with confidence ≥ 0.6 are 81% correct, and most mistakes fall into `other`, so
sorting errs toward landfill.
