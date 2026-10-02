# Split provenance

## UEC Food-256

Files: `uec_food256_fold1.csv` through `uec_food256_fold5.csv`.

The official UEC Food-256 release page and archive do **not** contain fixed
train/validation/test lists. They contain category directories, JPEG files,
bounding-box files, category maps, and a multiple-food list. Although later
papers commonly report five-fold cross-validation, their exact random lists
are not part of the original public release. Therefore these five files are a
CHEF project-generated protocol, not an official split.

Protocol: deterministic five-fold assignment with seed string
`CHEF-UECFOOD256-grouped-five-fold-v1`. Class-qualified image IDs have the form `class_id/stem`.
Files duplicated across category directories share the same stem and are kept
in the same test fold to prevent photograph leakage. Each of the 31,395
class/image associations is test data exactly once. No validation subset is
defined.

| Fold | Train | Test |
|---:|---:|---:|
| 1 | 25,116 | 6,279 |
| 2 | 25,115 | 6,280 |
| 3 | 25,117 | 6,278 |
| 4 | 25,116 | 6,279 |
| 5 | 25,116 | 6,279 |

Source archive inspected at `/home/root-user/projects/SCL/datasets/UECFOOD256`. The archive contains 31,395 unique
class-qualified JPEG paths and 31,645 bounding-box rows; repeated bounding-box
rows are annotations, not additional image files.

## ISIA Food-500

File: `isia_food500.csv`.

This is the exact official 60%/10%/30% split distributed with ISIA Food-500,
reconstructed from `train_finetune.txt`, `val_finetune.txt`, and
`test_finetune.txt`. It contains all 399,726 unique images:

- train: 239,379
- val: 40,204
- test: 120,143

The script verifies every class ID against `ISIAFood500_classLabel.txt` and
checks that every referenced JPEG exists below the official image directory.
Source metadata inspected at
`/home/root-user/projects/SCL/datasets/isiafood500/metadata_ISIAFood_500`.

Rebuild and validate both datasets with:

```bash
python prepare_food256_food500_splits.py
```
