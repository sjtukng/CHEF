# CHEF description-corpus data index

Generated at `2026-10-02T11:58:56.835474+00:00`. This directory adds explicit image, split, and category mappings without modifying the source description TXT files.

## Directory layout

```text
data/
├── README.md
├── descriptions/
│   ├── eth_food101/
│   ├── ucf_food256/            # uploaded directory name; dataset is UEC Food-256
│   └── isia_food500/
├── metadata/
│   ├── eth_food101.csv
│   ├── uec_food256.csv
│   ├── isia_food500.csv
│   ├── isia_food500_missing_descriptions.csv
│   └── metadata_summary.json
├── splits/
│   ├── eth_food101.csv
│   ├── uec_food256_fold1.csv ... uec_food256_fold5.csv
│   ├── isia_food500.csv
│   ├── split_summary.json
│   └── SOURCES.md
└── categories/
    ├── eth_food101.csv
    ├── uec_food256.csv
    └── isia_food500.csv
```

UEC Food-256 and ISIA Food-500 image archives are stored outside this release directory. Their uploaded per-class descriptions, validated metadata, category maps, and split indexes are included here.

## Food-101 descriptions and image mapping

The Food-101 descriptions are stored in `descriptions/eth_food101/`. Each class has one TXT file, and each non-empty line represents exactly one image. A line starts with an image identifier followed by its description.

`metadata/eth_food101.csv` has exactly 101,000 data rows and the columns:

```text
image_id,original_image_path,class_id,class_name,description_file,description_line
```

- `image_id` omits the image extension, for example `apple_pie/1005649`.
- `original_image_path` is relative to the official Food-101 root.
- `class_id` is zero-based and follows `meta/classes.txt` independently of all other datasets.
- `description_file` names the per-class TXT file.
- `description_line` is the one-based physical line number in that TXT file.

Consumers must join metadata and splits using `image_id`; they must not infer correspondence by sorting images and TXT lines.

## Food-256 and Food-500 metadata

The Food-256/Food-500 metadata, category, and missing-description CSV files are encoded as UTF-8 with BOM (`utf-8-sig`) so Unicode food names display correctly in Excel.

`metadata/uec_food256.csv` contains all 31,395 UEC class/image associations and every row resolves to a physical description line. The uploaded directory is named `ucf_food256`, but the released dataset identifier and CSV filename use the correct name `uec_food256`.

`metadata/isia_food500.csv` contains all 399,726 official ISIA image IDs. Of these, 399,466 resolve to uploaded description lines. The uploaded TXT corpus omits 260 image IDs, so those rows retain the class-level `description_file` but have an empty `description_line`. The exact affected IDs are recorded in `metadata/isia_food500_missing_descriptions.csv` (153 train, 21 validation, and 86 test). No description was fabricated or inferred by row order.

## Splits and leakage prevention

`splits/eth_food101.csv` contains all 101,000 image IDs: 75,750 `train` and 25,250 `test`. Its columns are `image_id,split`; allowed split values are `train`, `val`, and `test` (Food-101 has no validation rows in the official split).

`splits/isia_food500.csv` reproduces the official ISIA Food-500 split lists: 239,379 train, 40,204 validation, and 120,143 test images. `splits/uec_food256_fold1.csv` through `fold5.csv` contain a deterministic, physical-image-group-aware five-fold protocol (approximately 80% train and 20% test per fold). The UEC official archive does not publish fixed split lists, so these folds are explicitly project-generated rather than described as official. Exact provenance is in `splits/SOURCES.md`.

The published TXT files may contain descriptions for test images. However, training, semantic-matrix construction, and prototype construction must join against the split file and read descriptions only for the current task's and current fold's **training** image IDs. Test or validation descriptions must never enter training prototypes.

## Categories

The three category CSV files contain 101, 256, and 500 rows with `class_id,class_name,description_file`. Each dataset retains its own official numbering; no unified 857-class numbering is created. UEC class IDs are 1--256 and ISIA class IDs are 0--499.

## Provenance and unavailable historical statistics

The paper reports Qwen-VL-Max generation, the prompt `Generate a concise description of the food image, including its ingredients, cooking method, and visual features. The description should not exceed 77 tokens.`, and a frozen CLIP ViT-B/32 relative filter (`s_d > s_c`). These are paper-reported settings, not values verified from historical API logs.

The historical sampling parameters, immutable Qwen snapshot, maximum regeneration count, per-attempt history, and manual-correction history for the **legacy released TXT corpus** were not found. Therefore retry and manual-correction counts are unavailable and are not reconstructed from final text:

| Dataset | Retried images | Manually corrected images | Reason |
|---|---:|---:|---|
| ETH Food-101 | unavailable | unavailable | Only final legacy TXT descriptions are present. |
| UEC Food-256 | unavailable | unavailable | Final descriptions exist, but attempt logs are absent. |
| ISIA Food-500 | unavailable | unavailable | Final descriptions exist, but attempt logs are absent. |

No per-image retry or manual flag is added to `metadata/eth_food101.csv`, because the required historical records do not exist.

## Separate 2026 audited pilot (not legacy provenance)

- API model identifier: `qwen-vl-max`.
- Model version/call-date field: `2026-10-01`. This is not an immutable snapshot ID.
- Prompt: `generate a concise description of the food image, including its ingredients, cooking method, and visual features. The discription shoud not exceed 77 tokens.`
- `temperature=0.8`, `top_p=0.7`, `max_tokens=77`.
- Base seed: `3407`; each regeneration increments it by one.
- Maximum regenerations: `3`.
- CLIP: `openai_clip ViT-B/32`; checkpoint SHA-256 `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`.
- Filter: normalized cosine similarity, accepting only when `s_d > s_c`.

The separate audited pilot currently contains 597 images from apple_pie. It has 124 retried images (20.77%), 66 images awaiting manual correction (11.06%), and 0 completed manual corrections (0.00%). These values **do not describe the released legacy 101,000-description corpus**.

## Validation guarantees

The preparation script verifies all of the following before replacing generated CSV files:

- 101,000 unique description image IDs and 101 category files;
- every description ID occurs in the official train/test metadata exactly once;
- every original image path exists;
- the class encoded in each image ID matches its TXT filename and class mapping;
- every `description_line` points to the actual physical TXT line;
- split counts are exactly 75,750 train and 25,250 test;
- ISIA split lists cover 399,726 unique, existing images with the official 60%/10%/30% counts;
- every UEC class-qualified image appears once in every fold and is test data in exactly one fold;
- duplicate UEC physical photographs remain wholly within one fold;
- all 31,395 UEC metadata rows resolve to existing images and physical TXT lines;
- ISIA metadata covers all 399,726 split IDs, with 399,466 validated line links and 260 explicitly audited missing descriptions.

Rebuild with:

```bash
python prepare_dataset_release.py
python prepare_food256_food500_splits.py
python prepare_description_metadata.py
```
