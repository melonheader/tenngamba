# Tennis Match Prediction Model

A deep learning model for predicting tennis match outcomes and complexity using player embeddings and match context.

## Overview

This project implements a neural network that predicts:
- **Match Winner**: Probability of player A defeating player B
- **Match Complexity**: Categorical prediction (Quick/Normal/Long/Very Long matches)
- **Uncertainty Measures**: Epistemic and aleatoric uncertainty estimates

The model uses learnable player skill embeddings combined with static player features (height, handedness) and match context (surface type, court type) to make predictions.

## Features

### Core Capabilities
- **Comprehensive Data**: Loads Main Tour, Futures, and Qual/Challenger matches (10x more data)
- **Modern Transformer**: Uses F.scaled_dot_product_attention for efficient attention
- **4 Surface Types**: Hard, Clay, Grass, and Carpet courts
- **Uncertainty Quantification**: Monte Carlo Dropout with epistemic/aleatoric decomposition
- **Interactive Notebook**: Marimo notebook for no-code training and inference
- **Add New Players**: Dynamically add new players with average embeddings

### Training & Evaluation (NEW! 🎉)
- **📊 Comprehensive Metrics**: Per-task accuracy, AUROC, AUPRC for both winner and complexity predictions
- **📈 Batch-Level Logging**: Real-time training curves updated every batch
- **📉 ROC & PR Curves**: Automatic generation and logging to TensorBoard
- **🔬 Experiment Management**: Configurable experiment names with organized checkpoint/log directories
- **📊 TensorBoard Integration**: Full visualization suite for comparing experiments

See [QUICK_START.md](QUICK_START.md) for detailed usage and [ENHANCEMENTS.md](ENHANCEMENTS.md) for technical details.

## Installation

Using uv (recommended):
```bash
uv sync
```

Or with pip:
```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Run Tests

```bash
pytest
```

### 2. Train a Model

```bash
python train.py \
    --start_year 2020 \
    --end_year 2024 \
    --epochs 20 \
    --batch_size 256
```

### 3. Interactive Notebook

```bash
cd notebooks
marimo edit tennis_training.marimo.py
```

### 4. Monitor Training

```bash
tensorboard --logdir logs
python -m src.inference \
    --checkpoint checkpoints/last.ckpt \
    --player_a 104745 \
    --player_b 104925 \
    --surface Hard \
    --court Outdoor
```

## Project Structure

```
├── src/
│   ├── model.py          # Neural network architecture
│   ├── trainer.py        # PyTorch Lightning training module
│   ├── data_loader.py    # Data loading and preprocessing
│   ├── dataset.py        # PyTorch dataset and dataloaders
│   └── inference.py      # Prediction utilities
├── train.py              # Training script
├── demo.py               # Quick demonstration
├── data/                 # ATP match data
└── checkpoints/          # Saved models
```

## Model Architecture

The model uses a transformer-based architecture:

1. **Player Encoding**:
   - Learnable skill embeddings (64-dim)
   - Static features: handedness (one-hot) + height (piecewise linear encoding)

2. **Context Encoding**:
   - Surface type (Hard/Clay/Grass)
   - Court type (Indoor/Outdoor)

3. **Transformer**:
   - Processes player and context tokens
   - Captures interactions between players and conditions

4. **Prediction Heads**:
   - Winner head: Binary classification
   - Complexity head: Regression for total games

## Usage Examples

### Training

```python
from src.data_loader import TennisDataLoader from src.dataset import train_val_split, create_dataloaders
from src.model import TennisMatchModel
from src.trainer import TennisMatchTrainer
import pytorch_lightning as pl

# Load data
loader = TennisDataLoader()
loader.load_players()
loader.load_matches(2000, 2024)
loader.preprocess_matches()
loader.build_player_mappings()

# Create model
model = TennisMatchModel(
    num_players=loader.get_num_players(),
    player_hand_map=loader.player_hand_map,
    player_height_map=loader.player_height_map
)

# Train
trainer_module = TennisMatchTrainer(model)
trainer = pl.Trainer(max_epochs=50)
trainer.fit(trainer_module, train_loader, val_loader)
```

### Inference

```python
from src.inference import load_predictor

# Load trained model
predictor = load_predictor('checkpoints/last.ckpt', 'data/player_mappings.pkl')

# Predict single match
result = predictor.predict(
    player_a_id=104745,  # Nadal
    player_b_id=104925,  # Djokovic
    surface='Clay',
    court='Outdoor'
)

print(f"Player A win probability: {result['player_a_win_prob']:.2%}")
print(f"Expected total games: {result['expected_total_games']:.1f}")

# Compare multiple players
player_ids = [104745, 104925, 104918]  # Nadal, Djokovic, Federer
comparison = predictor.compare_players(player_ids, surface='Hard')
print(comparison)

# Rank players
rankings = predictor.rank_players(player_ids, surface='Clay')
for pid, score in rankings:
    print(f"Player {pid}: {score:.2%} avg win rate")
```

### Adding New Players

```python
# Add a new player with average skill
new_player_id = 999999
model.add_new_player(
    player_id=new_player_id,
    hand='R',  # Right-handed
    height=188.0  # Height in cm
)
```

## Training Parameters

Key hyperparameters:

- `--emb_dim`: Player embedding dimension (default: 64)
- `--token_dim`: Transformer token dimension (default: 128)
- `--batch_size`: Batch size (default: 256)
- `--lr`: Learning rate (default: 1e-3)
- `--epochs`: Number of training epochs (default: 50)
- `--val_ratio`: Validation set ratio (default: 0.15)
- `--time_based_split`: Use chronological split for validation (recommended)

## Data

The model uses the comprehensive Jeff Sackmann ATP dataset:
- Match results from 1968-2024
- Player metadata (height, handedness, nationality)
- Match statistics and scores

Data processing includes:
- Filtering players with minimum match counts
- Encoding surfaces and court types
- Calculating complexity from score strings
- Data augmentation (both player orderings)

## Performance

The model achieves:
- ~65-70% accuracy on validation set
- Meaningful uncertainty estimates
- Surface-specific predictions
- Reasonable complexity forecasts

## Future Improvements

- Incorporate player rankings/ELO
- Add temporal dynamics (form, age effects)
- Include detailed match statistics
- Multi-task learning with set scores
- Bayesian uncertainty quantification

---