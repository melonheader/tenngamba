# Model Improvement Ideas

## 1. Player Age Encoding

### Current State
The model disregards player age, which is indeed crucial for tennis performance prediction. Players typically:
- **Peak years**: 24-28 (physical prime + experience)
- **Decline phase**: After 30 (recovery slower, injuries more common)
- **Early career**: < 23 (developing, inconsistent)

### Available Data
Good news! The ATP match data **already contains age information**:
- `winner_age`: Age of winner at match time
- `loser_age`: Age of loser at match time
- `tourney_date`: Date of tournament (can extract year)

### Implementation Approaches

#### **Option A: Direct Age as Continuous Feature** ⭐ RECOMMENDED
Simplest and most effective approach.

**Pros:**
- Direct signal, no information loss
- Model learns non-linear age effects through network
- Easy to implement

**Cons:**
- Requires normalization
- Linear embedding might miss complex age curves

**Implementation:**
```python
# In data_loader.py preprocessing
df['winner_age_norm'] = (df['winner_age'] - 25) / 10  # Center at 25, scale by decade
df['loser_age_norm'] = (df['loser_age'] - 25) / 10

# In model.py
class TennisMatchModel(nn.Module):
    def __init__(self, ...):
        # Add age embedding layer
        self.age_proj = nn.Linear(1, 16)  # Project age to 16-dim embedding
        
        # Update player projection to include age
        player_feat_dim = player_emb_dim + self.static_dim + 16  # +16 for age
        self.player_proj = nn.Linear(player_feat_dim, token_dim)
    
    def forward(self, pA, pB, surface, court, age_a, age_b):
        # ... existing skill and static embeddings ...
        
        # Age embeddings
        age_emb_a = self.age_proj(age_a.unsqueeze(-1))  # (B, 16)
        age_emb_b = self.age_proj(age_b.unsqueeze(-1))  # (B, 16)
        
        # Concatenate: [skill, static, age]
        emb_a = torch.cat([skill_a, static_a, age_emb_a], dim=-1)
        emb_b = torch.cat([skill_b, static_b, age_emb_b], dim=-1)
        
        # ... rest of forward pass ...
```

#### **Option B: Sinusoidal Age Encoding**
Similar to positional encoding in transformers - smooth, continuous representation.

**Pros:**
- Captures periodic/cyclical patterns
- Smooth interpolation between ages
- No learned parameters

**Implementation:**
```python
def sinusoidal_age_encoding(age, dim=16):
    """
    age: (B,) tensor of ages
    dim: embedding dimension (must be even)
    """
    position = age.unsqueeze(-1)  # (B, 1)
    div_term = torch.exp(torch.arange(0, dim, 2).float() * 
                         -(np.log(10000.0) / dim))
    
    pe = torch.zeros(age.size(0), dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.to(age.device)
```

#### **Option C: Age Bins with Learnable Embeddings**
Discretize age into career stages.

**Pros:**
- Model learns distinct embeddings per stage
- Captures non-linear effects explicitly
- Interpretable (can visualize embeddings per stage)

**Cons:**
- Loss of granularity
- Arbitrary bin boundaries

**Implementation:**
```python
class TennisMatchModel(nn.Module):
    def __init__(self, ...):
        # Age bins: Junior (< 21), Rising (21-24), Prime (25-29), Veteran (30-34), Late (35+)
        self.age_bins = [0, 21, 25, 30, 35, 100]
        self.age_embed = nn.Embedding(5, 16)  # 5 age categories
    
    def age_to_bin(self, age):
        # Convert continuous age to bin index
        bins = torch.tensor(self.age_bins, device=age.device)
        return torch.searchsorted(bins, age, right=False).clamp(0, 4)
    
    def forward(self, ..., age_a, age_b):
        age_bin_a = self.age_to_bin(age_a)
        age_bin_b = self.age_to_bin(age_b)
        
        age_emb_a = self.age_embed(age_bin_a)
        age_emb_b = self.age_embed(age_bin_b)
```

#### **Option D: Age + Age Difference** ⭐ BEST HYBRID
Encode both absolute age AND relative age difference.

**Rationale:**
- Absolute age: Captures individual performance curves
- Age difference: "Experience gap" matters (30-year-old vs 20-year-old has advantage)

**Implementation:**
```python
class TennisMatchModel(nn.Module):
    def __init__(self, ...):
        self.age_proj = nn.Linear(1, 12)  # Absolute age
        self.age_diff_proj = nn.Linear(1, 4)  # Age difference
        
        player_feat_dim = player_emb_dim + self.static_dim + 12  # +12 for age
        self.player_proj = nn.Linear(player_feat_dim, token_dim)
        
        # Age difference as context feature
        context_dim = 6 + 4  # original 6 + age_diff
        self.context_proj = nn.Linear(context_dim, token_dim)
    
    def forward(self, pA, pB, surface, court, age_a, age_b):
        # Individual age embeddings
        age_emb_a = self.age_proj(age_a.unsqueeze(-1))
        age_emb_b = self.age_proj(age_b.unsqueeze(-1))
        
        emb_a = torch.cat([skill_a, static_a, age_emb_a], dim=-1)
        emb_b = torch.cat([skill_b, static_b, age_emb_b], dim=-1)
        
        # Age difference as contextual feature
        age_diff = (age_a - age_b).unsqueeze(-1)  # Positive if A older
        age_diff_emb = self.age_diff_proj(age_diff)
        
        context = torch.cat([surface, court, age_diff_emb], dim=-1)
```

### Recommendation
**Start with Option A** (direct age) for simplicity, then try **Option D** (age + difference) for better results.

---

## 2. Cross-Attention vs Self-Attention

### Current Architecture
```
[Player A Token] ──┐
[Player B Token] ──┼──> Self-Attention ──> [Updated Tokens]
[Context Token]  ──┘
```

All tokens attend to all other tokens symmetrically.

### Proposed: Cross-Attention

#### **What is Cross-Attention?**
Instead of tokens attending to themselves, we have:
- **Query**: One set of features (e.g., Player A)
- **Key/Value**: Another set of features (e.g., Player B + Context)

This models **directed interaction**: "Given my features, how do I match up against opponent?"

#### **Why It Makes Sense for Tennis**

**1. Asymmetric Matchups**
Tennis matchups are inherently directional:
- Federer vs Nadal on clay: Nadal advantage
- Federer vs Nadal on grass: Federer advantage
- Cross-attention naturally captures: "How do my strengths exploit opponent's weaknesses?"

**2. Style Matchups**
Different playing styles interact:
- Baseline grinder vs serve-and-volley
- Left-hander vs right-hander advantage
- Cross-attention can learn: "Given opponent style X and my style Y, what's my advantage?"

**3. Explicit Opponent Modeling**
Current self-attention mixes all information. Cross-attention keeps:
- Self-representation separate
- Opponent-relative features explicit

#### **Architecture Options**

##### **Option 1: Bidirectional Cross-Attention** ⭐ RECOMMENDED

```python
class TennisMatchModel(nn.Module):
    def __init__(self, ...):
        # Cross-attention: Player A queries Player B
        self.cross_attn_a = nn.MultiheadAttention(token_dim, num_heads=4)
        self.cross_attn_b = nn.MultiheadAttention(token_dim, num_heads=4)
        
        # Self-attention for context integration
        self.self_attn = nn.MultiheadAttention(token_dim, num_heads=4)
    
    def forward(self, ...):
        # ... get token_a, token_b, context_token ...
        
        # Player A attends to Player B + Context
        query_a = token_a.unsqueeze(1)  # (B, 1, D)
        key_value_b = torch.stack([token_b, context_token], dim=1)  # (B, 2, D)
        a_vs_b, _ = self.cross_attn_a(
            query_a.transpose(0, 1),  # (1, B, D) for PyTorch API
            key_value_b.transpose(0, 1),  # (2, B, D)
            key_value_b.transpose(0, 1)
        )
        a_vs_b = a_vs_b.transpose(0, 1).squeeze(1)  # (B, D)
        
        # Player B attends to Player A + Context
        query_b = token_b.unsqueeze(1)
        key_value_a = torch.stack([token_a, context_token], dim=1)
        b_vs_a, _ = self.cross_attn_b(
            query_b.transpose(0, 1),
            key_value_a.transpose(0, 1),
            key_value_a.transpose(0, 1)
        )
        b_vs_a = b_vs_a.transpose(0, 1).squeeze(1)  # (B, D)
        
        # Winner prediction using cross-attended features
        winner_feat = self.dropout(a_vs_b - b_vs_a)
        winner_logit = self.winner_head(winner_feat).squeeze(-1)
```

**Interpretation:**
- `a_vs_b`: "How player A matches up against player B in this context"
- `b_vs_a`: "How player B matches up against player A in this context"
- Difference captures relative advantage

##### **Option 2: Context-Mediated Cross-Attention**

Context acts as query, players as memory.

```python
def forward(self, ...):
    # Context queries both players
    player_keys = torch.stack([token_a, token_b], dim=1)  # (B, 2, D)
    
    matchup_features, weights = self.cross_attn(
        context_token.unsqueeze(1).transpose(0, 1),  # Query: context
        player_keys.transpose(0, 1),  # Key: both players
        player_keys.transpose(0, 1)   # Value: both players
    )
    
    # Attention weights show which player context favors
    # weights shape: (B, 1, 2) - distribution over [player_a, player_b]
```

**Interpretation:**
- Context asks: "Which player does this surface/court favor?"
- Learns style-surface interactions automatically

##### **Option 3: Hybrid Self + Cross**

Combine both mechanisms for maximum expressiveness.

```python
def forward(self, ...):
    # Stage 1: Self-attention (like current model)
    tokens = torch.stack([token_a, token_b, context_token], dim=1)
    self_attended, _ = self.self_attn(
        tokens.transpose(0, 1),
        tokens.transpose(0, 1),
        tokens.transpose(0, 1)
    )
    tokens_self = self_attended.transpose(0, 1)  # (B, 3, D)
    
    # Stage 2: Cross-attention between players
    a_cross_b, _ = self.cross_attn(
        tokens_self[:, 0:1, :].transpose(0, 1),  # Player A
        tokens_self[:, 1:2, :].transpose(0, 1),  # Player B
        tokens_self[:, 1:2, :].transpose(0, 1)
    )
    
    b_cross_a, _ = self.cross_attn(
        tokens_self[:, 1:2, :].transpose(0, 1),  # Player B
        tokens_self[:, 0:1, :].transpose(0, 1),  # Player A
        tokens_self[:, 0:1, :].transpose(0, 1)
    )
    
    # Combine self-attended and cross-attended features
    feat_a = tokens_self[:, 0, :] + a_cross_b.transpose(0, 1).squeeze(1)
    feat_b = tokens_self[:, 1, :] + b_cross_a.transpose(0, 1).squeeze(1)
```

**Benefits:**
- Self-attention: Global context integration
- Cross-attention: Explicit opponent modeling
- Best of both worlds

#### **Pros of Cross-Attention**

1. **Explicit Matchup Modeling**: Directly represents "A vs B" interaction
2. **Asymmetric Relationships**: Captures directional advantages (A→B ≠ B→A)
3. **Interpretability**: Attention weights show which opponent features matter
4. **Style Matchups**: Can learn "serve-volley beats baseliner on grass"
5. **Theoretical Soundness**: Tennis is pairwise competitive game → cross-attention is natural

#### **Cons of Cross-Attention**

1. **More Parameters**: Need separate Q/K/V projections for cross-attention
2. **Computational Cost**: Running attention twice (A→B and B→A)
3. **Training Complexity**: More hyperparameters to tune
4. **Overfitting Risk**: More capacity might overfit on small datasets

#### **Is It Sound?**

**YES**, cross-attention is theoretically well-motivated for this task:

- Tennis is a **two-agent competitive game** → cross-attention models agent interactions
- Matchups have **asymmetric dynamics** → cross-attention captures directionality  
- Style matchups exist (e.g., lefty vs righty) → cross-attention learns these
- Current self-attention works but is **less explicit** about opponent modeling

### Recommendation

**Start with Option 1 (Bidirectional Cross-Attention)**:
1. Replace self-attention with cross-attention
2. Compare validation AUROC with baseline
3. Visualize attention weights to see what model learns

If cross-attention improves performance, try **Option 3 (Hybrid)** for maximum expressiveness.

---

## Experimental Plan

### Phase 1: Age Encoding
1. **Baseline**: Train current model without age
2. **Experiment 1**: Add age as continuous feature (Option A)
3. **Experiment 2**: Add age + age difference (Option D)
4. **Compare**: Validation AUROC, especially for young vs old matchups

### Phase 2: Cross-Attention
1. **Baseline**: Current self-attention model (with best age encoding from Phase 1)
2. **Experiment 1**: Bidirectional cross-attention (Option 1)
3. **Experiment 2**: Hybrid self + cross (Option 3)
4. **Compare**: Validation AUROC, training time, attention weight interpretability

### Phase 3: Analysis
- **Ablation study**: Does age help more than cross-attention (or vice versa)?
- **Error analysis**: Which matchups improve most? (young vs old, style matchups)
- **Attention visualization**: What opponent features does cross-attention focus on?

## Expected Improvements
- **Age encoding**: +2-4% validation AUROC (based on domain importance)
- **Cross-attention**: +1-3% validation AUROC (architectural improvement)
- **Combined**: +3-6% total improvement

Tennis is highly age-dependent, so age encoding likely has bigger impact than cross-attention architecture change.
