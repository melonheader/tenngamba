# Quick Reference: Cross-Attention + Age Features

## What Changed?

### 1. ✅ Fixed Validation Ratio Bug
- Data loading no longer hardcodes `val_ratio=0.15`
- Now uses slider value from training section

### 2. ✅ Age Encoding (Piecewise Linear Encoding)
**How it works:**
- Ages normalized: `(age - 25) / 10` (center at peak, scale by decade)
- PLE encoding: 20 bins from 16-40 years, smooth falloff
- Added to static features alongside hand and height

**Key code:**
```python
# In model
age_denorm = age_norm * 10.0 + 25.0
age_emb = piecewise_linear_encode(age_denorm, self.age_bins)
static_features = [hand, height, age]  # Combined

# In prediction
age_a_norm = (25 - 25) / 10 = 0.0  # Default: 25 years old
```

### 3. ✅ Bidirectional Cross-Attention
**Instead of:** All tokens attend to each other (self-attention)  
**Now:** Each player explicitly attends to opponent + context

```
Player A: "How do I match up vs Player B in this context?"
Player B: "How do I match up vs Player A in this context?"
```

**Benefits:**
- Explicit matchup modeling (A→B ≠ B→A)
- Captures style interactions (serve-volley vs baseliner)
- Attention weights show what opponent features matter

### 4. ✅ Age Difference in Context
Context now includes: `[surface, court, age_difference]`
- Positive age_diff: Player A is older (more experience?)
- Negative age_diff: Player B is older

### 5. ✅ Stronger Regularization
- Dropout: 0.3 (was 0.1)
- Label smoothing: 0.1
- Gradient clipping: 1.0
- Weight decay: Configurable slider (default 0.01)

---

## How to Use

### Training
```bash
marimo edit notebooks/tennis_training.marimo.py
```

1. Load data (2020-2024)
2. Configure training:
   - `Weight Decay`: 0.01 (combat overfitting)
   - `Player Emb`: 64 (or reduce to 48 to reduce overfitting)
   - `Token Dim`: 128 (or reduce to 96)
   - `Epochs`: 10
   - `Patience`: 3
3. Click "Train Model"
4. Monitor TensorBoard: `tensorboard --logdir logs/`

### Prediction
1. Enter player names (e.g., "Djokovic", "Nadal")
2. **Set ages** (e.g., 36, 37) ← NEW!
3. Select surface & court
4. Click "Predict Match"

### Comparing Ages
Try different ages for same matchup:
- Djokovic (36) vs Nadal (37) on Clay
- Djokovic (25) vs Nadal (26) on Clay
- See how predictions change!

---

## Expected Improvements

| Metric | Before | After (Expected) |
|--------|--------|------------------|
| Validation AUROC | ~0.65 | ~0.70-0.75 |
| Train/Val Gap | Large (5-10%) | Small (2-5%) |
| Overfitting | After epoch 1 | Continues improving |

**Age impact:** Should see better predictions for:
- Young vs veteran matchups
- Age-dependent surfaces (Clay = stamina)
- Career trajectory predictions

**Cross-attention impact:** Should see better predictions for:
- Style matchups (e.g., Federer vs Nadal)
- Surface-specific interactions
- Lefty vs righty advantages

---

## Files to Check

### Core Implementation:
- `src/model_crossattn.py` - New cross-attention model
- `src/data_loader.py` - Age extraction (lines 118-125, 203-209)
- `src/dataset.py` - Age in batches (lines 24-26, 38-40)
- `src/trainer.py` - Age parameters (lines 30-36, 245-274)

### Notebook:
- Cell 3: Imports (now uses `TennisMatchModelCrossAttention`)
- Cell 5: Training config (added `weight_decay` slider)
- Cell 6: Model instantiation (added `age_bins=20`)
- Cell 9: Prediction UI (added age sliders)
- Cell 10: Prediction call (passes ages)

---

## Troubleshooting

### "Model still overfits after epoch 1"
- Increase `weight_decay`: Try 0.02 or 0.03
- Reduce model capacity: `player_emb=48`, `token_dim=96`
- Increase validation ratio: `val_ratio=0.20`

### "Validation loss doesn't improve"
- Too much regularization: Reduce `weight_decay` to 0.005
- Too small model: Increase `player_emb=96`, `token_dim=192`
- Check data: Make sure ages are loading correctly

### "Age doesn't seem to help"
- Check age range in data loading output
- Try age-critical matchups (young vs old)
- Visualize predictions at different ages

---

## Quick Experiments

### 1. Age Ablation
Train two models (same hyperparameters):
- Model A: With age encoding ✅
- Model B: Without age (use old `src/model.py`)
Compare validation AUROC

### 2. Cross-Attention Ablation  
Compare:
- `src/model_crossattn.py` (cross-attention) ✅
- `src/model.py` (self-attention) with age added
Isolate cross-attention contribution

### 3. Age Sensitivity
Fix all inputs except age:
```python
predict_match(djokovic, nadal, clay, outdoor, age_a=20, age_b=25)
predict_match(djokovic, nadal, clay, outdoor, age_a=25, age_b=25)
predict_match(djokovic, nadal, clay, outdoor, age_a=30, age_b=25)
predict_match(djokovic, nadal, clay, outdoor, age_a=35, age_b=25)
```
Plot win probability vs age curve

---

## TensorBoard Metrics

After training, check:
```bash
tensorboard --logdir logs/your_experiment_name
```

**Scalars to Monitor:**
- `train/total_loss_step` - Should decrease smoothly
- `val/winner_auroc` - Should increase past epoch 1
- `val/complexity_auroc` - Multi-class performance
- Gap between train/val accuracy - Should be <5%

**Images to Check:**
- `val/winner_roc_curve` - Should bend toward top-left corner
- `val/winner_prc_curve` - Should bend toward top-right corner
- `val/complexity_roc_curve` - Per-class discrimination

---

## Next Steps

1. **Train baseline**: Use same data, see if validation improves
2. **Analyze errors**: Which matchups does model get wrong?
3. **Age analysis**: Plot prediction vs age for fixed matchup
4. **Attention viz**: Extract and plot attention weights
5. **Temporal split**: Train on 2020-2023, test on 2024

---

## Questions?

Check these docs:
- `IMPLEMENTATION_SUMMARY.md` - Detailed technical summary
- `docs/MODEL_IMPROVEMENTS.md` - Design rationale
- `docs/IMPLEMENTATION_EXAMPLES.md` - Code snippets
- `QUICK_START.md` - Training pipeline guide

Good luck! 🎾🚀
