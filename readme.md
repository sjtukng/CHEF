# CHEF: CLIP-based Hybrid Expert Framework

A deep learning framework for food classification using Mixture of Experts (MoE) with CLIP embeddings.

## Quick Start

### 1. Install Dependencies
```bash
pip install torch torchvision timm transformers matplotlib scikit-learn
```

### 2. Prepare Data
1. Download Food-101 dataset
2. Place it in `data/` directory
3. Run preprocessing scripts:
```bash
python compute_class_embedding.py
python compute_group_embedding.py
python balanced_group.py
```

### 3. Configure Paths
Edit `config.py` to set your data paths.

### 4. Train Model
```bash
python main.py
```

## Project Structure

- `main.py` - Main training script
- `config.py` - Configuration settings
- `data_loader.py` - Dataset and data loading
- `model/` - Model architecture (TADEN, MoE)
- `trainer.py` - Training loop
- `utils.py` - Utility functions
- `test.py` - Testing script
- `visualization/` - Visualization scripts

## Key Features

- Uses CLIP for text and image embeddings
- Mixture of Experts (MoE) for specialized classification
- Distributed Data Parallel (DDP) training
- Food-101 dataset (101 food categories)

## Note

The code has a typo: `worLd_size` should be `world_size`. You may need to fix this in `main.py` if you encounter issues.

For detailed explanations, see the Chinese documentation in `readme.txt`.