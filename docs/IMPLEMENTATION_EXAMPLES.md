# Implementation Examples - Age & Cross-Attention

## Quick Start: Add Age Encoding (Minimal Changes)

### 1. Update Data Loader

Add age extraction in `src/data_loader.py`:

```python
def preprocess_matches(self, min_matches_per_player: int = 10) -> pd.DataFrame:
    """Clean and preprocess match data"""
    df = self.matches_df.copy()
    
    # ... existing preprocessing ...
    
    # Add age normalization (NEW)
    df['winner_age'] = df['winner_age'].fillna(df['winner_age'].median())
    df['loser_age'] = df['loser_age'].fillna(df['loser_age'].median())
    df['winner_age_norm'] = (df['winner_age'] - 25.0) / 10.0  # Center at 25, scale by decade
    df['loser_age_norm'] = (df['loser_age'] - 25.0) / 10.0
    
    print(f"  Age range: {df['winner_age'].min():.1f} - {df['winner_age'].max():.1f}")
    
    return df
```

### 2. Update Dataset

Modify `src/dataset.py` to include age in batches:

```python
class TennisDataset(torch.utils.data.Dataset):
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # ... existing code ...
        
        return {
            'player_a': pA_idx,
            'player_b': pB_idx,
            'surface': surface_encoded,
            'court': court_encoded,
            'winner': winner,
            'complexity': complexity,
            'age_a': row['winner_age_norm'] if is_correct_order else row['loser_age_norm'],  # NEW
            'age_b': row['loser_age_norm'] if is_correct_order else row['winner_age_norm'],   # NEW
        }
```

### 3. Update Model

Modify `src/model.py`:

```python
class TennisMatchModel(nn.Module):
    def __init__(self, num_players, player_hand_map, player_height_map,
                 player_emb_dim=64, height_bins=14, context_dim=6, token_dim=128,
                 use_age=True):  # NEW parameter
        super().__init__()
        
        # ... existing initialization ...
        
        self.use_age = use_age
        if use_age:
            self.age_proj = nn.Linear(1, 16)  # NEW: Age embedding
            age_dim = 16
        else:
            age_dim = 0
        
        # Update player projection dimension
        player_feat_dim = player_emb_dim + self.static_dim + age_dim  # Include age
        self.player_proj = nn.Linear(player_feat_dim, token_dim)
        
        # ... rest of initialization ...
    
    def forward(self, pA, pB, surface, court, age_a=None, age_b=None):
        skill_a = self.player_skill_embed(pA)
        skill_b = self.player_skill_embed(pB)
        static_a = self.get_static_embedding(pA)
        static_b = self.get_static_embedding(pB)
        
        # Build player embeddings
        emb_parts_a = [skill_a, static_a]
        emb_parts_b = [skill_b, static_b]
        
        if self.use_age and age_a is not None:
            age_emb_a = self.age_proj(age_a.unsqueeze(-1))  # (B, 1) -> (B, 16)
            age_emb_b = self.age_proj(age_b.unsqueeze(-1))
            emb_parts_a.append(age_emb_a)
            emb_parts_b.append(age_emb_b)
        
        emb_a = torch.cat(emb_parts_a, dim=-1)
        emb_b = torch.cat(emb_parts_b, dim=-1)
        
        # ... rest of forward pass unchanged ...
```

### 4. Update Trainer

Modify `src/trainer.py` to pass age to model:

```python
def training_step(self, batch, batch_idx):
    outputs = self.model(
        batch['player_a'], batch['player_b'],
        F.one_hot(batch['surface'], num_classes=4).float(),
        F.one_hot(batch['court'], num_classes=2).float(),
        batch.get('age_a'),  # NEW
        batch.get('age_b')   # NEW
    )
    # ... rest unchanged ...

def validation_step(self, batch, batch_idx):
    outputs = self.model(
        batch['player_a'], batch['player_b'],
        F.one_hot(batch['surface'], num_classes=4).float(),
        F.one_hot(batch['court'], num_classes=2).float(),
        batch.get('age_a'),  # NEW
        batch.get('age_b')   # NEW
    )
    # ... rest unchanged ...
```

---

## Advanced: Cross-Attention Implementation

### Complete Cross-Attention Model

Replace the attention mechanism in `src/model.py`:

```python
class TennisMatchModelCrossAttention(nn.Module):
    def __init__(self, num_players, player_hand_map, player_height_map,
                 player_emb_dim=64, height_bins=14, context_dim=6, token_dim=128):
        super().__init__()
        
        # ... [copy all initialization from original model until transformer section] ...
        
        # Cross-attention: Player A attends to Player B + Context
        self.cross_attn_a = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True  # Use batch_first for simpler API
        )
        
        # Cross-attention: Player B attends to Player A + Context
        self.cross_attn_b = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        
        # Layer norms for residual connections
        self.norm_a = nn.LayerNorm(token_dim)
        self.norm_b = nn.LayerNorm(token_dim)
        
        # Feed-forward networks per player
        self.ff_a = nn.Sequential(
            nn.Linear(token_dim, 4 * token_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(4 * token_dim, token_dim),
            nn.Dropout(0.1)
        )
        
        self.ff_b = nn.Sequential(
            nn.Linear(token_dim, 4 * token_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(4 * token_dim, token_dim),
            nn.Dropout(0.1)
        )
        
        self.norm_ff_a = nn.LayerNorm(token_dim)
        self.norm_ff_b = nn.LayerNorm(token_dim)
        
        # ... [rest of initialization: dropout, heads, etc.] ...
    
    def forward(self, pA, pB, surface, court, age_a=None, age_b=None):
        # ... [same player embedding code as before] ...
        
        # Get player tokens and context
        token_a = self.player_proj(emb_a)  # (B, token_dim)
        token_b = self.player_proj(emb_b)  # (B, token_dim)
        
        context = torch.cat([surface, court], dim=-1)
        context_token = self.context_proj(context)  # (B, token_dim)
        
        # ===== Cross-Attention Block =====
        
        # Player A attends to [Player B, Context]
        query_a = token_a.unsqueeze(1)  # (B, 1, token_dim)
        kv_for_a = torch.stack([token_b, context_token], dim=1)  # (B, 2, token_dim)
        
        attn_out_a, attn_weights_a = self.cross_attn_a(
            query=query_a,
            key=kv_for_a,
            value=kv_for_a,
            need_weights=True  # For visualization
        )  # (B, 1, token_dim), (B, 1, 2)
        
        # Residual connection + LayerNorm
        token_a = self.norm_a(token_a + attn_out_a.squeeze(1))
        
        # Feed-forward network for player A
        token_a = self.norm_ff_a(token_a + self.ff_a(token_a))
        
        
        # Player B attends to [Player A, Context]
        query_b = token_b.unsqueeze(1)  # (B, 1, token_dim)
        kv_for_b = torch.stack([token_a, context_token], dim=1)  # (B, 2, token_dim)
        
        attn_out_b, attn_weights_b = self.cross_attn_b(
            query=query_b,
            key=kv_for_b,
            value=kv_for_b,
            need_weights=True
        )  # (B, 1, token_dim), (B, 1, 2)
        
        # Residual connection + LayerNorm
        token_b = self.norm_b(token_b + attn_out_b.squeeze(1))
        
        # Feed-forward network for player B
        token_b = self.norm_ff_b(token_b + self.ff_b(token_b))
        
        
        # ===== Prediction Heads (same as before) =====
        
        feat_a = token_a
        feat_b = token_b
        
        # Winner prediction
        winner_feat = self.dropout(feat_a - feat_b)
        winner_logit = self.winner_head(winner_feat).squeeze(-1)
        
        # Complexity prediction
        combined_feat = self.dropout(torch.cat([feat_a, feat_b], dim=-1))
        complexity_logits = self.complexity_head(combined_feat)
        
        return {
            'winner_logit': winner_logit,
            'complexity_logits': complexity_logits,
            'attn_weights_a': attn_weights_a,  # NEW: For visualization
            'attn_weights_b': attn_weights_b   # NEW: For visualization
        }
```

### Attention Visualization

Add this to visualize what cross-attention learns:

```python
def visualize_attention(model, batch, player_names):
    """
    Visualize cross-attention weights
    
    Args:
        model: TennisMatchModelCrossAttention
        batch: Dictionary with match data
        player_names: List of [player_a_name, player_b_name]
    """
    import matplotlib.pyplot as plt
    
    model.eval()
    with torch.no_grad():
        outputs = model(
            batch['player_a'], batch['player_b'],
            F.one_hot(batch['surface'], num_classes=4).float(),
            F.one_hot(batch['court'], num_classes=2).float(),
            batch.get('age_a'), batch.get('age_b')
        )
    
    # Get attention weights (averaged over batch)
    attn_a = outputs['attn_weights_a'].mean(dim=0).squeeze(0).cpu().numpy()  # (2,)
    attn_b = outputs['attn_weights_b'].mean(dim=0).squeeze(0).cpu().numpy()  # (2,)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Player A attention
    labels_a = [f'{player_names[1]} (Opponent)', 'Context']
    ax1.bar(labels_a, attn_a)
    ax1.set_title(f'{player_names[0]} Attention Distribution')
    ax1.set_ylabel('Attention Weight')
    ax1.set_ylim([0, 1])
    
    # Player B attention
    labels_b = [f'{player_names[0]} (Opponent)', 'Context']
    ax2.bar(labels_b, attn_b)
    ax2.set_title(f'{player_names[1]} Attention Distribution')
    ax2.set_ylabel('Attention Weight')
    ax2.set_ylim([0, 1])
    
    plt.tight_layout()
    return fig
```

---

## Hybrid: Age + Cross-Attention

Best of both worlds implementation:

```python
class TennisMatchModelAdvanced(nn.Module):
    """
    Combines:
    1. Age encoding (continuous + difference)
    2. Cross-attention between players
    3. Context integration
    """
    
    def __init__(self, num_players, player_hand_map, player_height_map,
                 player_emb_dim=64, height_bins=14, context_dim=6, token_dim=128):
        super().__init__()
        
        # ... [player embeddings, static features] ...
        
        # Age encodingsself.age_proj = nn.Linear(1, 12)  # Absolute age -> 12-dim
        self.age_diff_proj = nn.Linear(1, 4)  # Age difference -> 4-dim
        
        # Player projection includes age
        player_feat_dim = player_emb_dim + self.static_dim + 12
        self.player_proj = nn.Linear(player_feat_dim, token_dim)
        
        # Context includes age difference
        context_dim_total = context_dim + 4  # surface(4) + court(2) + age_diff(4)
        self.context_proj = nn.Linear(context_dim_total, token_dim)
        
        # Cross-attention blocks
        self.cross_attn_a = nn.MultiheadAttention(token_dim, num_heads=4, batch_first=True, dropout=0.1)
        self.cross_attn_b = nn.MultiheadAttention(token_dim, num_heads=4, batch_first=True, dropout=0.1)
        
        # ... [layer norms, feed-forward, heads] ...
    
    def forward(self, pA, pB, surface, court, age_a, age_b):
        # ... [skill and static embeddings] ...
        
        # Encode individual ages
        age_emb_a = self.age_proj(age_a.unsqueeze(-1))  # (B, 12)
        age_emb_b = self.age_proj(age_b.unsqueeze(-1))  # (B, 12)
        
        # Build player embeddings with age
        emb_a = torch.cat([skill_a, static_a, age_emb_a], dim=-1)
        emb_b = torch.cat([skill_b, static_b, age_emb_b], dim=-1)
        
        token_a = self.player_proj(emb_a)
        token_b = self.player_proj(emb_b)
        
        # Encode age difference as context feature
        age_diff = (age_a - age_b).unsqueeze(-1)  # (B, 1) - positive if A older
        age_diff_emb = self.age_diff_proj(age_diff)  # (B, 4)
        
        # Build context with age difference
        context = torch.cat([surface, court, age_diff_emb], dim=-1)
        context_token = self.context_proj(context)
        
        # Cross-attention (same as before)
        # ... [cross-attention blocks] ...
        
        # Predictions
        # ... [winner and complexity heads] ...
```

---

## Testing Your Implementation

### Ablation Test Script

```python
def test_age_encoding():
    """Compare models with/without age"""
    from src.model import TennisMatchModel
    from src.trainer import TennisMatchTrainer
    
    # Load data
    loader = TennisDataLoader()
    loader.load_players()
    loader.load_matches(2020, 2024)
    full_df = loader.preprocess_matches()
    
    # Experiment 1: Without age (baseline)
    model_baseline = TennisMatchModel(
        num_players=loader.get_num_players(),
        player_hand_map=loader.player_hand_map,
        player_height_map=loader.player_height_map,
        use_age=False  # Disable age
    )
    
    # Experiment 2: With age
    model_with_age = TennisMatchModel(
        num_players=loader.get_num_players(),
        player_hand_map=loader.player_hand_map,
        player_height_map=loader.player_height_map,
        use_age=True  # Enable age
    )
    
    # Train both and compare validation AUROC
    # ... [training code] ...
    
    print(f"Baseline AUROC: {baseline_auroc:.4f}")
    print(f"With Age AUROC: {with_age_auroc:.4f}")
    print(f"Improvement: {with_age_auroc - baseline_auroc:.4f} ({(with_age_auroc/baseline_auroc - 1)*100:.1f}%)")
```

### Expected Results

Based on domain knowledge:
- **Age encoding**: Should improve AUROC by 2-4% (age is highly predictive)
- **Cross-attention**: Should improve AUROC by 1-3% (better interaction modeling)
- **Combined**: Should improve AUROC by 3-6% total

Age likely has bigger impact than architecture change, since player age is one of the strongest predictors in tennis.
