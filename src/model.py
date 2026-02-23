import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class TennisMatchModel(nn.Module):
    def __init__(self, num_players, player_hand_map, player_height_map,
                 player_emb_dim=64, height_bins=14, context_dim=6, token_dim=128):
        super().__init__()

        self.num_players = num_players
        self.emb_dim = player_emb_dim
        self.height_bins_count = height_bins
        self.static_dim = 2 + height_bins  # 2 for hand one-hot, rest for height encoding

        # learnt skill embeds
        self.player_skill_embed = nn.Embedding(num_players, player_emb_dim)
        
        # Initialize with small random values
        nn.init.normal_(self.player_skill_embed.weight, mean=0.0, std=0.1)

        # Height encoding bins (piecewise linear)
        self.height_bins = torch.linspace(160, 210, height_bins)

        self.player_hand_map = player_hand_map  # Dict[player_id] -> 0 (R) or 1 (L)
        self.player_height_map = player_height_map  # Dict[player_id] -> float

        # Player feature projection (skill + static -> token_dim)
        player_feat_dim = player_emb_dim + self.static_dim
        self.player_proj = nn.Linear(player_feat_dim, token_dim)

        # Context encoder
        self.context_proj = nn.Linear(context_dim, token_dim)

        # Modern transformer implementation using scaled_dot_product_attention
        self.token_dim = token_dim
        self.nheads = 4
        self.head_dim = token_dim // self.nheads
        assert token_dim % self.nheads == 0, "token_dim must be divisible by nheads"
        
        # Multi-head attention projections
        self.qkv_proj = nn.Linear(token_dim, 3 * token_dim, bias=True)
        self.out_proj = nn.Linear(token_dim, token_dim, bias=True)
        
        # Feed-forward network
        self.ff_linear1 = nn.Linear(token_dim, 4 * token_dim)
        self.ff_linear2 = nn.Linear(4 * token_dim, token_dim)
        
        # Layer norms
        self.norm1 = nn.LayerNorm(token_dim)
        self.norm2 = nn.LayerNorm(token_dim)

        self.dropout = nn.Dropout(0.3)  # Increased from 0.1 to combat overfitting
        self.winner_head = nn.Linear(token_dim, 1)
        # Complexity is now categorical: 0-18 games, 19-24, 25-30, 31+ (4 classes)
        self.complexity_head = nn.Linear(2 * token_dim, 4)

    def piecewise_linear_encode(self, x):
        # x: Tensor of shape (B,) in cm
        diffs = torch.abs(x.unsqueeze(1) - self.height_bins.to(x.device))  # (B, bins)
        encoded = 1.0 - diffs / 10.0  # linear falloff within 10cm radius
        return torch.clamp(encoded, min=0.0, max=1.0)  # (B, bins)

    def get_static_embedding(self, player_ids):
        hand_idx = torch.tensor([self.player_hand_map[pid.item()] for pid in player_ids], device=player_ids.device)
        height_val = torch.tensor([self.player_height_map[pid.item()] for pid in player_ids], dtype=torch.float32, device=player_ids.device)

        # One-hot encoding for hand (R=0, L=1) - just 2 dimensions
        hand_onehot = F.one_hot(hand_idx, num_classes=2).float()  # (B, 2)
        
        # Piecewise linear encoding for height
        height_emb = self.piecewise_linear_encode(height_val)  # (B, height_bins_count)

        # Concatenate hand (2-dim) + height (height_bins_count-dim)
        return torch.cat([hand_onehot.detach(), height_emb.detach()], dim=-1)  # (B, static_dim)
    
    def multi_head_attention(self, x):
        """Modern multi-head attention using scaled_dot_product_attention"""
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        qkv = self.qkv_proj(x)  # (B, seq_len, 3 * token_dim)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.nheads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, nheads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention (efficient fused implementation)
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=0.3 if self.training else 0.0,  # Increased from 0.1
            is_causal=False
        )
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()  # (B, seq_len, nheads, head_dim)
        attn_output = attn_output.reshape(batch_size, seq_len, self.token_dim)
        output = self.out_proj(attn_output)
        
        return output
    
    def feed_forward(self, x):
        """Feed-forward network with GELU activation"""
        return self.ff_linear2(F.gelu(self.ff_linear1(x)))

    def forward(self, pA, pB, surface, court):
        skill_a = self.player_skill_embed(pA)
        skill_b = self.player_skill_embed(pB)
        static_a = self.get_static_embedding(pA)
        static_b = self.get_static_embedding(pB)

        emb_a = torch.cat([skill_a, static_a], dim=-1)
        emb_b = torch.cat([skill_b, static_b], dim=-1)
        
        # Project to token dimension
        token_a = self.player_proj(emb_a)
        token_b = self.player_proj(emb_b)

        context = torch.cat([surface, court], dim=-1)
        context_token = self.context_proj(context)

        # Stack tokens: [player_a, player_b, context]
        x = torch.stack([token_a, token_b, context_token], dim=1)  # (B, 3, token_dim)
        
        # Transformer layer with modern architecture
        # Self-attention block
        attn_output = self.multi_head_attention(self.norm1(x))
        x = x + self.dropout(attn_output)  # Residual connection
        
        # Feed-forward block
        ff_output = self.feed_forward(self.norm2(x))
        x = x + self.dropout(ff_output)  # Residual connection
        
        # Extract player features
        feat_a = x[:, 0, :]
        feat_b = x[:, 1, :]

        # Winner prediction
        winner_feat = self.dropout(feat_a - feat_b)
        winner_logit = self.winner_head(winner_feat).squeeze(-1)

        # Complexity prediction (4-class classification)
        combined_feat = self.dropout(torch.cat([feat_a, feat_b], dim=-1))
        complexity_logits = self.complexity_head(combined_feat)  # (B, 4)

        return {
            'winner_logit': winner_logit,
            'complexity_logits': complexity_logits
        }
    
    def add_new_player(self, player_id: int, hand: str = 'R', height: float = 185.0) -> int:
        """Add a new player with average embeddings
        
        Args:
            player_id: The player ID (typically from dataset)
            hand: 'R' or 'L' for right or left handed
            height: Height in cm
        
        Returns:
            The index of the newly added player
        """
        # Calculate average embedding from existing players
        avg_embedding = self.player_skill_embed.weight.data.mean(dim=0)
        
        # Create new embedding layer with one more player
        new_num_players = self.num_players + 1
        new_embed = nn.Embedding(new_num_players, self.emb_dim)
        
        # Copy old weights
        new_embed.weight.data[:self.num_players] = self.player_skill_embed.weight.data
        
        # Set new player's embedding to average
        new_embed.weight.data[self.num_players] = avg_embedding
        
        # Replace old embedding
        self.player_skill_embed = new_embed
        
        # Add to hand and height maps
        hand_idx = 0 if hand == 'R' else 1
        self.player_hand_map[player_id] = hand_idx
        self.player_height_map[player_id] = height
        
        old_idx = self.num_players
        self.num_players = new_num_players
        
        print(f"Added player {player_id} at index {old_idx} (hand={hand}, height={height}cm)")
        return old_idx
    
    def get_player_embedding(self, player_idx: torch.Tensor) -> torch.Tensor:
        """Get skill embedding for a player (useful for analysis)"""
        return self.player_skill_embed(player_idx)
