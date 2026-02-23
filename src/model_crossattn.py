import torch
import torch.nn as nn
import torch.nn.functional as F


class TennisMatchModelCrossAttention(nn.Module):
    """
    Enhanced tennis match prediction model with:
    1. Age encoding using piecewise linear encoding (PLE)
    2. Bidirectional cross-attention for explicit matchup modeling
    """
    
    def __init__(self, num_players, player_hand_map, player_height_map,
                 player_emb_dim=64, height_bins=14, age_bins=20, context_dim=6, token_dim=128):
        super().__init__()

        self.num_players = num_players
        self.emb_dim = player_emb_dim
        self.height_bins_count = height_bins
        self.age_bins_count = age_bins
        self.static_dim = 2 + height_bins + age_bins  # hand(2) + height + age

        # Learnt skill embeddings
        self.player_skill_embed = nn.Embedding(num_players, player_emb_dim)
        nn.init.normal_(self.player_skill_embed.weight, mean=0.0, std=0.1)

        # Piecewise linear encoding bins
        self.height_bins = torch.linspace(160, 210, height_bins)  # cm
        self.age_bins = torch.linspace(16, 40, age_bins)  # years (denormalized range)

        self.player_hand_map = player_hand_map
        self.player_height_map = player_height_map

        # Player feature projection (skill + static -> token_dim)
        player_feat_dim = player_emb_dim + self.static_dim
        self.player_proj = nn.Linear(player_feat_dim, token_dim)

        # Context encoder (includes age difference as additional feature)
        # surface(4) + court(2) + age_diff(1) = 7
        self.context_proj = nn.Linear(context_dim + 1, token_dim)

        # Cross-attention: Player A attends to [Player B, Context]
        self.token_dim = token_dim
        self.nheads = 1
        self.cross_attn_a = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=self.nheads,
            dropout=0.3,  # Increased dropout to combat overfitting
            batch_first=True
        )
        
        # Cross-attention: Player B attends to [Player A, Context]
        self.cross_attn_b = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=self.nheads,
            dropout=0.3,
            batch_first=True
        )
        
        # Layer norms for residual connections
        self.norm_a = nn.LayerNorm(token_dim)
        self.norm_b = nn.LayerNorm(token_dim)
        
        # Feed-forward networks per player
        self.ff_a = nn.Sequential(
            nn.Linear(token_dim, 4 * token_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(4 * token_dim, token_dim),
            nn.Dropout(0.3)
        )
        
        self.ff_b = nn.Sequential(
            nn.Linear(token_dim, 4 * token_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(4 * token_dim, token_dim),
            nn.Dropout(0.3)
        )
        
        self.norm_ff_a = nn.LayerNorm(token_dim)
        self.norm_ff_b = nn.LayerNorm(token_dim)

        # Final dropout and prediction heads
        self.dropout = nn.Dropout(0.3)
        self.winner_head = nn.Linear(token_dim, 1)
        self.complexity_head = nn.Linear(2 * token_dim, 4)  # 4-class complexity

    def piecewise_linear_encode(self, x, bins):
        """
        Piecewise linear encoding (PLE) - same as used for height
        
        Args:
            x: Tensor of shape (B,) with values to encode
            bins: Tensor of bin centers
        
        Returns:
            Tensor of shape (B, len(bins)) with smooth encoding
        """
        diffs = torch.abs(x.unsqueeze(1) - bins.to(x.device))  # (B, bins)
        encoded = 1.0 - diffs / 10.0  # Linear falloff within 10 unit radius
        return torch.clamp(encoded, min=0.0, max=1.0)

    def get_static_embedding(self, player_ids, ages_norm):
        """
        Get static features for players including age
        
        Args:
            player_ids: Tensor of player indices (B,)
            ages_norm: Tensor of normalized ages (B,) - normalized as (age - 25) / 10
        
        Returns:
            Tensor of shape (B, static_dim) with [hand, height, age] features
        """
        # Hand encoding
        hand_idx = torch.tensor([self.player_hand_map[pid.item()] for pid in player_ids], 
                               device=player_ids.device)
        hand_onehot = F.one_hot(hand_idx, num_classes=2).float()  # (B, 2)
        
        # Height encoding
        height_val = torch.tensor([self.player_height_map[pid.item()] for pid in player_ids], 
                                 dtype=torch.float32, device=player_ids.device)
        height_emb = self.piecewise_linear_encode(height_val, self.height_bins)  # (B, height_bins)
        
        # Age encoding - denormalize from normalized values
        # ages_norm is (age - 25) / 10, so age = ages_norm * 10 + 25
        ages_denorm = ages_norm * 10.0 + 25.0  # Convert back to actual age
        age_emb = self.piecewise_linear_encode(ages_denorm, self.age_bins)  # (B, age_bins)
        
        # Concatenate: hand(2) + height + age
        return torch.cat([hand_onehot.detach(), height_emb.detach(), age_emb], dim=-1)

    def forward(self, pA, pB, surface, court, age_a, age_b):
        """
        Forward pass with cross-attention
        
        Args:
            pA: Player A indices (B,)
            pB: Player B indices (B,)
            surface: One-hot surface encoding (B, 4)
            court: One-hot court encoding (B, 2)
            age_a: Normalized age of player A (B,)
            age_b: Normalized age of player B (B,)
        
        Returns:
            Dictionary with winner_logit and complexity_logits
        """
        # Get player embeddings
        skill_a = self.player_skill_embed(pA)
        skill_b = self.player_skill_embed(pB)
        
        # Get static features (including age)
        static_a = self.get_static_embedding(pA, age_a)
        static_b = self.get_static_embedding(pB, age_b)

        # Combine skill and static features
        emb_a = torch.cat([skill_a, static_a], dim=-1)
        emb_b = torch.cat([skill_b, static_b], dim=-1)
        
        # Project to token dimension
        token_a = self.player_proj(emb_a)  # (B, token_dim)
        token_b = self.player_proj(emb_b)  # (B, token_dim)

        # Build context with age difference
        age_diff = (age_a - age_b).unsqueeze(-1)  # (B, 1) - positive if A older
        context = torch.cat([surface, court, age_diff], dim=-1)  # (B, 7)
        context_token = self.context_proj(context)  # (B, token_dim)

        # ===== Bidirectional Cross-Attention =====
        
        # Player A attends to [Player B, Context]
        query_a = token_a.unsqueeze(1)  # (B, 1, token_dim)
        kv_for_a = torch.stack([token_b, context_token], dim=1)  # (B, 2, token_dim)
        
        attn_out_a, attn_weights_a = self.cross_attn_a(
            query=query_a,
            key=kv_for_a,
            value=kv_for_a,
            need_weights=True
        )  # (B, 1, token_dim), (B, 1, 2)
        
        # Residual connection + LayerNorm
        token_a = self.norm_a(token_a + attn_out_a.squeeze(1))
        
        # Feed-forward network for player A
        token_a = self.norm_ff_a(token_a + self.ff_a(token_a))
        
        # Player B attends to [Player A, Context]
        # Note: Use original token_a (before cross-attn update) as key/value
        query_b = token_b.unsqueeze(1)  # (B, 1, token_dim)
        kv_for_b = torch.stack([self.player_proj(emb_a), context_token], dim=1)  # (B, 2, token_dim)
        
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
        
        # ===== Prediction Heads =====
        
        feat_a = token_a
        feat_b = token_b
        
        # Winner prediction: difference captures relative advantage
        winner_feat = self.dropout(feat_a - feat_b)
        winner_logit = self.winner_head(winner_feat).squeeze(-1)
        
        # Complexity prediction: concatenation captures joint information
        combined_feat = self.dropout(torch.cat([feat_a, feat_b], dim=-1))
        complexity_logits = self.complexity_head(combined_feat)
        
        return {
            'winner_logit': winner_logit,
            'complexity_logits': complexity_logits,
            'attn_weights_a': attn_weights_a,  # For visualization
            'attn_weights_b': attn_weights_b   # For visualization
        }
