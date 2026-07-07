from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.event_embedding_features import attach_player_names


ROLE_PAD = 0
ROLE_SERVER = 1
ROLE_RETURNER = 2

HAND_UNKNOWN = 2

DEFAULT_STAR_PLAYER_NAMES = {
    "Andre Agassi",
    "Andy Murray",
    "Andy Roddick",
    "Angelique Kerber",
    "Arantxa Sanchez Vicario",
    "Aryna Sabalenka",
    "Ashleigh Barty",
    "Bjorn Borg",
    "Boris Becker",
    "Carlos Alcaraz",
    "Caroline Wozniacki",
    "Coco Gauff",
    "Daniil Medvedev",
    "Elena Rybakina",
    "Garbine Muguruza",
    "Iga Swiatek",
    "Ivan Lendl",
    "Jannik Sinner",
    "Jennifer Capriati",
    "Jimmy Connors",
    "John McEnroe",
    "Justine Henin",
    "Kim Clijsters",
    "Li Na",
    "Lindsay Davenport",
    "Lleyton Hewitt",
    "Marat Safin",
    "Maria Sharapova",
    "Martina Hingis",
    "Martina Navratilova",
    "Mats Wilander",
    "Monica Seles",
    "Naomi Osaka",
    "Novak Djokovic",
    "Petra Kvitova",
    "Pete Sampras",
    "Rafael Nadal",
    "Roger Federer",
    "Serena Williams",
    "Simona Halep",
    "Stan Wawrinka",
    "Stefan Edberg",
    "Steffi Graf",
    "Venus Williams",
    "Victoria Azarenka",
}


@dataclass(frozen=True)
class TextHistoryCrossEncoderConfig:
    vocab_size: int
    token_dim: int = 64
    nheads: int = 4
    encoder_layers: int = 1
    dropout: float = 0.1
    max_history_tokens: int = 256
    recency_surface_buckets: int = 9
    age_buckets: int = 7
    height_buckets: int = 6
    hand_buckets: int = 3
    season_buckets: int = 5
    round_buckets: int = 9
    tour_buckets: int = 3
    history_depth_buckets: int = 4
    summary_query_count: int = 4


class TextHistoryMatchDataset(Dataset):
    def __init__(self, examples: pd.DataFrame):
        self.examples = examples.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.examples.iloc[idx]
        return {
            "player_a_name": str(row["player_a_name"]),
            "player_b_name": str(row["player_b_name"]),
            "tokens_a": row["tokens_a"],
            "roles_a": row["roles_a"],
            "tokens_b": row["tokens_b"],
            "roles_b": row["roles_b"],
            "surface_flags_a": row["surface_flags_a"],
            "surface_flags_b": row["surface_flags_b"],
            "recency_surface_flags_a": row["recency_surface_flags_a"],
            "recency_surface_flags_b": row["recency_surface_flags_b"],
            "surface": int(row["surface_id"]),
            "age_bucket_a": int(row["age_bucket_a"]),
            "age_bucket_b": int(row["age_bucket_b"]),
            "height_bucket_a": int(row["height_bucket_a"]),
            "height_bucket_b": int(row["height_bucket_b"]),
            "hand_a": int(row["hand_a"]),
            "hand_b": int(row["hand_b"]),
            "history_depth_bucket_a": _history_depth_bucket_id(int(row["history_a_points"])),
            "history_depth_bucket_b": _history_depth_bucket_id(int(row["history_b_points"])),
            "season": int(row["season_id"]),
            "round": int(row["round_id"]),
            "tour": int(row["tour_id"]),
            "same_country": int(row["same_country_flag"]),
            "winner": float(row["winner_is_a"]),
            "total_points": float(row["target_total_points"]),
            "future_win_rate_a": float(row.get("future_win_rate_a", 0.0)),
            "future_win_rate_b": float(row.get("future_win_rate_b", 0.0)),
            "future_total_points_a": float(row.get("future_total_points_a", 0.0)),
            "future_total_points_b": float(row.get("future_total_points_b", 0.0)),
            "future_trajectory_mask_a": float(row.get("future_trajectory_mask_a", 0.0)),
            "future_trajectory_mask_b": float(row.get("future_trajectory_mask_b", 0.0)),
            "future_tokens_a": row.get("future_tokens_a", []),
            "future_roles_a": row.get("future_roles_a", []),
            "future_surface_flags_a": row.get("future_surface_flags_a", []),
            "future_recency_surface_flags_a": row.get(
                "future_recency_surface_flags_a", []
            ),
            "future_tokens_b": row.get("future_tokens_b", []),
            "future_roles_b": row.get("future_roles_b", []),
            "future_surface_flags_b": row.get("future_surface_flags_b", []),
            "future_recency_surface_flags_b": row.get(
                "future_recency_surface_flags_b", []
            ),
            "future_text_mask_a": float(row.get("future_text_mask_a", 0.0)),
            "future_text_mask_b": float(row.get("future_text_mask_b", 0.0)),
            "future_star_label_a": float(row.get("future_star_label_a", 0.0)),
            "future_star_label_b": float(row.get("future_star_label_b", 0.0)),
        }


class PlayerHistoryViewDataset(Dataset):
    def __init__(self, examples: pd.DataFrame):
        self.examples = examples.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.examples.iloc[idx]
        return {
            "player_name": str(row["player_name"]),
            "tokens_left": row["tokens_left"],
            "roles_left": row["roles_left"],
            "surface_flags_left": row["surface_flags_left"],
            "recency_surface_flags_left": row["recency_surface_flags_left"],
            "tokens_right": row["tokens_right"],
            "roles_right": row["roles_right"],
            "surface_flags_right": row["surface_flags_right"],
            "recency_surface_flags_right": row["recency_surface_flags_right"],
            "age_bucket": int(row["age_bucket"]),
            "height_bucket": int(row["height_bucket"]),
            "hand": int(row["hand"]),
            "surface_id": int(row["surface_id"]),
            "tour_id": int(row["tour_id"]),
            "history_depth_bucket": int(row["history_depth_bucket"]),
        }


class TextHistoryCrossEncoder(nn.Module):
    """Encode prior decoded point text histories and cross-attend the matchup."""

    def __init__(self, config: TextHistoryCrossEncoderConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.token_dim, padding_idx=0)
        self.role_embedding = nn.Embedding(3, config.token_dim, padding_idx=ROLE_PAD)
        self.history_surface_embedding = nn.Embedding(3, config.token_dim, padding_idx=0)
        self.recency_surface_embedding = nn.Embedding(
            config.recency_surface_buckets, config.token_dim, padding_idx=0
        )
        self.recency_pool_embedding = nn.Embedding(
            config.recency_surface_buckets, 1, padding_idx=0
        )
        nn.init.zeros_(self.recency_pool_embedding.weight)
        self.history_pool_score = nn.Linear(config.token_dim, 1)
        nn.init.zeros_(self.history_pool_score.weight)
        nn.init.zeros_(self.history_pool_score.bias)
        self.position_embedding = nn.Embedding(config.max_history_tokens, config.token_dim)
        self.surface_embedding = nn.Embedding(5, config.token_dim)
        self.age_embedding = nn.Embedding(config.age_buckets, config.token_dim, padding_idx=0)
        self.height_embedding = nn.Embedding(
            config.height_buckets, config.token_dim, padding_idx=0
        )
        self.hand_embedding = nn.Embedding(config.hand_buckets, config.token_dim)
        self.season_embedding = nn.Embedding(config.season_buckets, config.token_dim, padding_idx=0)
        self.round_embedding = nn.Embedding(config.round_buckets, config.token_dim, padding_idx=0)
        self.tour_embedding = nn.Embedding(config.tour_buckets, config.token_dim, padding_idx=0)
        self.history_depth_embedding = nn.Embedding(
            config.history_depth_buckets, config.token_dim
        )
        nn.init.zeros_(self.history_depth_embedding.weight)
        self.country_embedding = nn.Embedding(2, config.token_dim)
        self.sparse_history_enabled = True
        self.cold_start_prior_enabled = True
        self.sparse_summary_enabled = True
        cold_start_dim = config.token_dim * 3
        self.cold_start_prior = nn.Sequential(
            nn.Linear(cold_start_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, config.token_dim),
        )
        nn.init.zeros_(self.cold_start_prior[-1].weight)
        nn.init.zeros_(self.cold_start_prior[-1].bias)
        self.cold_start_prior_gate = nn.Sequential(
            nn.Linear(cold_start_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )
        self.summary_queries = nn.Parameter(
            torch.zeros(config.summary_query_count, config.token_dim)
        )
        self.summary_attention = nn.MultiheadAttention(
            config.token_dim, config.nheads, dropout=config.dropout, batch_first=True
        )
        self.summary_norm = nn.LayerNorm(config.token_dim)
        summary_dim = config.token_dim * 3
        self.summary_delta = nn.Sequential(
            nn.Linear(summary_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, config.token_dim),
        )
        nn.init.zeros_(self.summary_delta[-1].weight)
        nn.init.zeros_(self.summary_delta[-1].bias)
        self.summary_gate = nn.Sequential(
            nn.Linear(summary_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )
        self.summary_winner_head = nn.Sequential(
            nn.Linear(config.token_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )
        self.summary_points_head = nn.Sequential(
            nn.Linear(config.token_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )
        self.summary_potential_head = nn.Sequential(
            nn.Linear(config.token_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=config.token_dim,
            nhead=config.nheads,
            dim_feedforward=config.token_dim * 4,
            dropout=config.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.history_encoder = nn.TransformerEncoder(layer, num_layers=config.encoder_layers)
        self.cross_attention = nn.MultiheadAttention(
            config.token_dim, config.nheads, dropout=config.dropout, batch_first=True
        )
        self.norm_a = nn.LayerNorm(config.token_dim)
        self.norm_b = nn.LayerNorm(config.token_dim)
        matchup_dim = config.token_dim * 5
        self.winner_head = nn.Sequential(
            nn.Linear(matchup_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )
        self.sparse_winner_head = nn.Sequential(
            nn.Linear(matchup_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )
        self.sparse_winner_gate = nn.Sequential(
            nn.Linear(config.token_dim * 4, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )
        self.points_head = nn.Sequential(
            nn.Linear(matchup_dim, config.token_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.token_dim, 1),
        )

    def encode_history(
        self,
        token_ids: torch.Tensor,
        roles: torch.Tensor,
        surface_flags: torch.Tensor,
        recency_surface_flags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        positions = torch.arange(token_ids.shape[1], device=token_ids.device).unsqueeze(0)
        x = (
            self.token_embedding(token_ids)
            + self.role_embedding(roles)
            + self.history_surface_embedding(surface_flags)
            + self.recency_surface_embedding(recency_surface_flags)
            + self.position_embedding(positions)
        )
        encoded = self.history_encoder(x, src_key_padding_mask=~mask.bool())
        return encoded * mask.unsqueeze(-1)

    def _masked_mean(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return values.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0).unsqueeze(-1)

    def pool_history(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        recency_surface_flags: torch.Tensor,
    ) -> torch.Tensor:
        scores = (
            self.history_pool_score(values).squeeze(-1)
            + self.recency_pool_embedding(recency_surface_flags).squeeze(-1)
        )
        scores = scores.masked_fill(~mask.bool(), float("-inf"))
        weights = torch.softmax(scores, dim=1).masked_fill(~mask.bool(), 0.0)
        return (values * weights.unsqueeze(-1)).sum(dim=1)

    def apply_cold_start_prior(
        self,
        player_state: torch.Tensor,
        player_context: torch.Tensor,
        history_depth: torch.Tensor,
        history_depth_bucket: torch.Tensor,
        context_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prior_input = torch.cat([player_context, history_depth, context_vec], dim=1)
        prior_delta = self.cold_start_prior(prior_input)
        sparse_applicable = (history_depth_bucket <= 1).float()
        if not self.cold_start_prior_enabled:
            sparse_applicable = torch.zeros_like(sparse_applicable)
        gate = torch.sigmoid(self.cold_start_prior_gate(prior_input).squeeze(1))
        gate = gate * sparse_applicable
        return player_state + gate.unsqueeze(1) * prior_delta, gate

    def apply_sparse_summary(
        self,
        player_state: torch.Tensor,
        encoded: torch.Tensor,
        mask: torch.Tensor,
        player_context: torch.Tensor,
        context_vec: torch.Tensor,
        history_depth_bucket: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query_context = player_context + context_vec
        queries = self.summary_queries.unsqueeze(0) + query_context.unsqueeze(1)
        summary_tokens, _ = self.summary_attention(
            query=queries,
            key=encoded,
            value=encoded,
            key_padding_mask=~mask.bool(),
            need_weights=False,
        )
        summary = self.summary_norm(summary_tokens).mean(dim=1)
        summary_input = torch.cat([summary, player_context, context_vec], dim=1)
        summary_delta = self.summary_delta(summary_input)
        sparse_applicable = (history_depth_bucket <= 1).float()
        if not self.sparse_summary_enabled:
            sparse_applicable = torch.zeros_like(sparse_applicable)
        gate = torch.sigmoid(self.summary_gate(summary_input).squeeze(1))
        gate = gate * sparse_applicable
        return player_state + gate.unsqueeze(1) * summary_delta, gate, summary

    def encode_player_state(
        self,
        token_ids: torch.Tensor,
        roles: torch.Tensor,
        surface_flags: torch.Tensor,
        recency_surface_flags: torch.Tensor,
        mask: torch.Tensor,
        age_bucket: torch.Tensor,
        height_bucket: torch.Tensor,
        hand: torch.Tensor,
        history_depth_bucket: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.encode_history(token_ids, roles, surface_flags, recency_surface_flags, mask)
        player_context = (
            self.age_embedding(age_bucket)
            + self.height_embedding(height_bucket)
            + self.hand_embedding(hand)
        )
        if history_depth_bucket is not None:
            player_context = player_context + self.history_depth_embedding(history_depth_bucket)
        return self.pool_history(encoded, mask, recency_surface_flags) + player_context

    def forward(
        self,
        tokens_a: torch.Tensor,
        roles_a: torch.Tensor,
        surface_flags_a: torch.Tensor,
        recency_surface_flags_a: torch.Tensor,
        mask_a: torch.Tensor,
        tokens_b: torch.Tensor,
        roles_b: torch.Tensor,
        surface_flags_b: torch.Tensor,
        recency_surface_flags_b: torch.Tensor,
        mask_b: torch.Tensor,
        surface: torch.Tensor,
        age_bucket_a: torch.Tensor,
        age_bucket_b: torch.Tensor,
        height_bucket_a: torch.Tensor,
        height_bucket_b: torch.Tensor,
        hand_a: torch.Tensor,
        hand_b: torch.Tensor,
        history_depth_bucket_a: torch.Tensor,
        history_depth_bucket_b: torch.Tensor,
        season: torch.Tensor,
        round: torch.Tensor,
        tour: torch.Tensor,
        same_country: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        encoded_a = self.encode_history(
            tokens_a, roles_a, surface_flags_a, recency_surface_flags_a, mask_a
        )
        encoded_b = self.encode_history(
            tokens_b, roles_b, surface_flags_b, recency_surface_flags_b, mask_b
        )
        player_context_a = (
            self.age_embedding(age_bucket_a)
            + self.height_embedding(height_bucket_a)
            + self.hand_embedding(hand_a)
            + self.history_depth_embedding(history_depth_bucket_a)
        )
        player_context_b = (
            self.age_embedding(age_bucket_b)
            + self.height_embedding(height_bucket_b)
            + self.hand_embedding(hand_b)
            + self.history_depth_embedding(history_depth_bucket_b)
        )
        history_depth_a = self.history_depth_embedding(history_depth_bucket_a)
        history_depth_b = self.history_depth_embedding(history_depth_bucket_b)
        context_vec = (
            self.surface_embedding(surface)
            + self.season_embedding(season)
            + self.round_embedding(round)
            + self.tour_embedding(tour)
            + self.country_embedding(same_country)
        )
        context = context_vec.unsqueeze(1)
        context_mask = torch.ones((surface.shape[0], 1), dtype=torch.bool, device=surface.device)
        pre_cross_a, cold_start_gate_a = self.apply_cold_start_prior(
            self.pool_history(encoded_a, mask_a, recency_surface_flags_a) + player_context_a,
            player_context_a,
            history_depth_a,
            history_depth_bucket_a,
            context_vec,
        )
        pre_cross_a, summary_gate_a, summary_embedding_a = self.apply_sparse_summary(
            pre_cross_a,
            encoded_a,
            mask_a,
            player_context_a,
            context_vec,
            history_depth_bucket_a,
        )
        pre_cross_b, cold_start_gate_b = self.apply_cold_start_prior(
            self.pool_history(encoded_b, mask_b, recency_surface_flags_b) + player_context_b,
            player_context_b,
            history_depth_b,
            history_depth_bucket_b,
            context_vec,
        )
        pre_cross_b, summary_gate_b, summary_embedding_b = self.apply_sparse_summary(
            pre_cross_b,
            encoded_b,
            mask_b,
            player_context_b,
            context_vec,
            history_depth_bucket_b,
        )

        keys_b = torch.cat([encoded_b, context], dim=1)
        keys_a = torch.cat([encoded_a, context], dim=1)
        key_mask_b = torch.cat([~mask_b.bool(), ~context_mask], dim=1)
        key_mask_a = torch.cat([~mask_a.bool(), ~context_mask], dim=1)

        crossed_a, _ = self.cross_attention(
            query=encoded_a,
            key=keys_b,
            value=keys_b,
            key_padding_mask=key_mask_b,
            need_weights=False,
        )
        crossed_b, _ = self.cross_attention(
            query=encoded_b,
            key=keys_a,
            value=keys_a,
            key_padding_mask=key_mask_a,
            need_weights=False,
        )
        pooled_a, cold_start_gate_a = self.apply_cold_start_prior(
            self.pool_history(
                self.norm_a(encoded_a + crossed_a), mask_a, recency_surface_flags_a
            )
            + player_context_a,
            player_context_a,
            history_depth_a,
            history_depth_bucket_a,
            context_vec,
        )
        pooled_a, summary_gate_a, _ = self.apply_sparse_summary(
            pooled_a,
            self.norm_a(encoded_a + crossed_a),
            mask_a,
            player_context_a,
            context_vec,
            history_depth_bucket_a,
        )
        pooled_b, cold_start_gate_b = self.apply_cold_start_prior(
            self.pool_history(
                self.norm_b(encoded_b + crossed_b), mask_b, recency_surface_flags_b
            )
            + player_context_b,
            player_context_b,
            history_depth_b,
            history_depth_bucket_b,
            context_vec,
        )
        pooled_b, summary_gate_b, _ = self.apply_sparse_summary(
            pooled_b,
            self.norm_b(encoded_b + crossed_b),
            mask_b,
            player_context_b,
            context_vec,
            history_depth_bucket_b,
        )
        matchup = torch.cat(
            [pooled_a, pooled_b, pooled_a - pooled_b, pooled_a * pooled_b, context_vec],
            dim=1,
        )
        base_winner_logit = self.winner_head(matchup).squeeze(1)
        sparse_winner_logit = self.sparse_winner_head(matchup).squeeze(1)
        sparse_gate_input = torch.cat(
            [
                history_depth_a,
                history_depth_b,
                torch.abs(history_depth_a - history_depth_b),
                context_vec,
            ],
            dim=1,
        )
        sparse_applicable = (
            torch.minimum(history_depth_bucket_a, history_depth_bucket_b) <= 1
        ).float()
        if not self.sparse_history_enabled:
            sparse_applicable = torch.zeros_like(sparse_applicable)
        sparse_winner_gate = (
            torch.sigmoid(self.sparse_winner_gate(sparse_gate_input).squeeze(1))
            * sparse_applicable
        )
        winner_logit = (
            base_winner_logit * (1.0 - sparse_winner_gate)
            + sparse_winner_logit * sparse_winner_gate
        )
        return {
            "winner_logit": winner_logit,
            "base_winner_logit": base_winner_logit,
            "sparse_winner_logit": sparse_winner_logit,
            "sparse_winner_gate": sparse_winner_gate,
            "cold_start_gate_a": cold_start_gate_a,
            "cold_start_gate_b": cold_start_gate_b,
            "summary_gate_a": summary_gate_a,
            "summary_gate_b": summary_gate_b,
            "total_points": self.points_head(matchup).squeeze(1),
            "player_a_embedding": pooled_a,
            "player_b_embedding": pooled_b,
            "player_a_pre_cross_embedding": pre_cross_a,
            "player_b_pre_cross_embedding": pre_cross_b,
            "player_a_summary_embedding": summary_embedding_a,
            "player_b_summary_embedding": summary_embedding_b,
            "summary_winner_logit_a": self.summary_winner_head(summary_embedding_a).squeeze(1),
            "summary_winner_logit_b": self.summary_winner_head(summary_embedding_b).squeeze(1),
            "summary_total_points_a": self.summary_points_head(summary_embedding_a).squeeze(1),
            "summary_total_points_b": self.summary_points_head(summary_embedding_b).squeeze(1),
            "summary_potential_logit_a": self.summary_potential_head(
                summary_embedding_a
            ).squeeze(1),
            "summary_potential_logit_b": self.summary_potential_head(
                summary_embedding_b
            ).squeeze(1),
        }


def build_text_history_examples(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    max_history_tokens: int = 256,
    min_history_tokens: int = 8,
    start_year: int | None = 2000,
) -> pd.DataFrame:
    events = pd.read_parquet(event_data_path)
    events["match_date"] = pd.to_datetime(events["match_date"])
    events = attach_player_names(events, pd.read_parquet(matches_path))
    events_by_match = {
        match_id: frame for match_id, frame in events.groupby("match_id", sort=False)
    }

    matches = pd.read_parquet(match_features_path).dropna(
        subset=["winner_is_a", "target_total_points", "match_date"]
    )
    matches["match_date"] = pd.to_datetime(matches["match_date"])
    if start_year is not None:
        matches = matches[matches["year"] >= start_year]
    matches = matches.sort_values(["match_date", "match_id"]).reset_index(drop=True)

    histories: defaultdict[str, dict[str, deque[int] | int]] = defaultdict(
        lambda: {
            "tokens": deque(maxlen=max_history_tokens),
            "roles": deque(maxlen=max_history_tokens),
            "surfaces": deque(maxlen=max_history_tokens),
            "dates": deque(maxlen=max_history_tokens),
            "points": 0,
        }
    )
    rows = []
    for _, match in matches.iterrows():
        player_a = str(match["player_a_name"])
        player_b = str(match["player_b_name"])
        match_events = events_by_match.get(match["match_id"], pd.DataFrame())
        target_view_a = _player_match_token_view(match_events, player_a)
        target_view_b = _player_match_token_view(match_events, player_b)
        history_a = histories[player_a]
        history_b = histories[player_b]
        tokens_a = list(history_a["tokens"])
        tokens_b = list(history_b["tokens"])
        if len(tokens_a) >= min_history_tokens and len(tokens_b) >= min_history_tokens:
            surface_id = _surface_id(match.get("surface"))
            match_date = pd.Timestamp(match["match_date"])
            rows.append(
                {
                    "match_id": match["match_id"],
                    "match_date": match["match_date"],
                    "year": int(match["year"]),
                    "player_a_name": player_a,
                    "player_b_name": player_b,
                    "surface": match.get("surface"),
                    "surface_id": surface_id,
                    "age_bucket_a": _age_bucket(match.get("player_a_age")),
                    "age_bucket_b": _age_bucket(match.get("player_b_age")),
                    "height_bucket_a": _height_bucket(match.get("player_a_height")),
                    "height_bucket_b": _height_bucket(match.get("player_b_height")),
                    "hand_a": _hand_id(match.get("player_a_hand")),
                    "hand_b": _hand_id(match.get("player_b_hand")),
                    "season_id": _season_id(match_date),
                    "round_id": _round_id(match.get("round")),
                    "tour_id": _tour_id(match.get("tour")),
                    "same_country_flag": _same_country_id(match.get("same_country")),
                    "tokens_a": tokens_a,
                    "roles_a": list(history_a["roles"]),
                    "surface_flags_a": _surface_match_flags(history_a["surfaces"], surface_id),
                    "recency_surface_flags_a": _surface_recency_flags(
                        history_a["surfaces"],
                        history_a["dates"],
                        surface_id,
                        match_date,
                    ),
                    "tokens_b": tokens_b,
                    "roles_b": list(history_b["roles"]),
                    "surface_flags_b": _surface_match_flags(history_b["surfaces"], surface_id),
                    "recency_surface_flags_b": _surface_recency_flags(
                        history_b["surfaces"],
                        history_b["dates"],
                        surface_id,
                        match_date,
                    ),
                    "history_a_tokens": len(tokens_a),
                    "history_b_tokens": len(tokens_b),
                    "history_a_points": int(history_a["points"]),
                    "history_b_points": int(history_b["points"]),
                    "target_tokens_a": target_view_a["tokens"],
                    "target_roles_a": target_view_a["roles"],
                    "target_surfaces_a": target_view_a["surfaces"],
                    "target_dates_a": target_view_a["dates"],
                    "target_tokens_b": target_view_b["tokens"],
                    "target_roles_b": target_view_b["roles"],
                    "target_surfaces_b": target_view_b["surfaces"],
                    "target_dates_b": target_view_b["dates"],
                    "winner_is_a": int(match["winner_is_a"]),
                    "target_total_points": float(match["target_total_points"]),
                }
            )
        for _, event in match_events.iterrows():
            _append_event_tokens(
                histories[str(event["server_name"])],
                event["token_ids"],
                ROLE_SERVER,
                _surface_id(event.get("surface")),
                pd.Timestamp(event["match_date"]),
            )
            _append_event_tokens(
                histories[str(event["returner_name"])],
                event["token_ids"],
                ROLE_RETURNER,
                _surface_id(event.get("surface")),
                pd.Timestamp(event["match_date"]),
            )
    return pd.DataFrame(rows)


def build_player_history_view_pairs(
    examples: pd.DataFrame,
    min_view_tokens: int = 4,
    max_view_tokens: int = 128,
) -> pd.DataFrame:
    if min_view_tokens <= 0:
        raise ValueError("min_view_tokens must be positive")
    if max_view_tokens <= 0:
        raise ValueError("max_view_tokens must be positive")
    rows = []
    for _, row in examples.iterrows():
        for side in ("a", "b"):
            tokens = list(row[f"tokens_{side}"])
            if len(tokens) < min_view_tokens * 2:
                continue
            roles = list(row[f"roles_{side}"])
            surface_flags = list(row[f"surface_flags_{side}"])
            recency_flags = list(row[f"recency_surface_flags_{side}"])
            split_at = len(tokens) // 2
            left = _history_window_slice(tokens, roles, surface_flags, recency_flags, 0, split_at)
            right = _history_window_slice(
                tokens, roles, surface_flags, recency_flags, split_at, len(tokens)
            )
            if len(left["tokens"]) < min_view_tokens or len(right["tokens"]) < min_view_tokens:
                continue
            left = _trim_history_view(left, max_view_tokens)
            right = _trim_history_view(right, max_view_tokens)
            rows.append(
                {
                    "player_name": str(row[f"player_{side}_name"]),
                    "tokens_left": left["tokens"],
                    "roles_left": left["roles"],
                    "surface_flags_left": left["surface_flags"],
                    "recency_surface_flags_left": left["recency_surface_flags"],
                    "tokens_right": right["tokens"],
                    "roles_right": right["roles"],
                    "surface_flags_right": right["surface_flags"],
                    "recency_surface_flags_right": right["recency_surface_flags"],
                    "age_bucket": int(row[f"age_bucket_{side}"]),
                    "height_bucket": int(row[f"height_bucket_{side}"]),
                    "hand": int(row[f"hand_{side}"]),
                    "history_points": int(row[f"history_{side}_points"]),
                    "surface_id": int(row["surface_id"]),
                    "tour_id": int(row["tour_id"]),
                    "history_depth_bucket": _history_depth_bucket_id(
                        int(row[f"history_{side}_points"])
                    ),
                }
            )
    return pd.DataFrame(rows)


def add_future_trajectory_targets(
    examples: pd.DataFrame, future_window_matches: int = 3
) -> pd.DataFrame:
    if future_window_matches <= 0:
        raise ValueError("future_window_matches must be positive")
    frame = examples.sort_values(["match_date", "match_id"]).reset_index(drop=True).copy()
    for side in ("a", "b"):
        frame[f"future_win_rate_{side}"] = 0.0
        frame[f"future_total_points_{side}"] = 0.0
        frame[f"future_trajectory_mask_{side}"] = 0.0
    appearances: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for idx, row in frame.iterrows():
        winner_is_a = int(row["winner_is_a"])
        for side in ("a", "b"):
            player_name = str(row[f"player_{side}_name"])
            player_won = winner_is_a if side == "a" else 1 - winner_is_a
            appearances[player_name].append(
                {
                    "idx": int(idx),
                    "side": side,
                    "player_won": float(player_won),
                    "total_points": float(row["target_total_points"]),
                }
            )
    for rows in appearances.values():
        for position, current in enumerate(rows):
            future_rows = rows[position + 1 : position + 1 + future_window_matches]
            if not future_rows:
                continue
            side = str(current["side"])
            idx = int(current["idx"])
            frame.at[idx, f"future_win_rate_{side}"] = float(
                np.mean([future["player_won"] for future in future_rows])
            )
            frame.at[idx, f"future_total_points_{side}"] = float(
                np.mean([future["total_points"] for future in future_rows])
            )
            frame.at[idx, f"future_trajectory_mask_{side}"] = 1.0
    return frame


def add_future_text_window_targets(
    examples: pd.DataFrame,
    future_window_matches: int = 3,
    max_future_tokens: int = 256,
) -> pd.DataFrame:
    if future_window_matches <= 0:
        raise ValueError("future_window_matches must be positive")
    if max_future_tokens <= 0:
        raise ValueError("max_future_tokens must be positive")
    frame = examples.sort_values(["match_date", "match_id"]).reset_index(drop=True).copy()
    for side in ("a", "b"):
        frame[f"future_tokens_{side}"] = [[] for _ in range(len(frame))]
        frame[f"future_roles_{side}"] = [[] for _ in range(len(frame))]
        frame[f"future_surface_flags_{side}"] = [[] for _ in range(len(frame))]
        frame[f"future_recency_surface_flags_{side}"] = [[] for _ in range(len(frame))]
        frame[f"future_text_mask_{side}"] = 0.0
    appearances: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for idx, row in frame.iterrows():
        for side in ("a", "b"):
            appearances[str(row[f"player_{side}_name"])].append(
                {
                    "idx": int(idx),
                    "side": side,
                    "tokens": list(row.get(f"target_tokens_{side}", [])),
                    "roles": list(row.get(f"target_roles_{side}", [])),
                    "surfaces": list(row.get(f"target_surfaces_{side}", [])),
                    "dates": list(row.get(f"target_dates_{side}", [])),
                }
            )
    for rows in appearances.values():
        for position, current in enumerate(rows):
            future_rows = rows[position + 1 : position + 1 + future_window_matches]
            if not future_rows:
                continue
            tokens: list[int] = []
            roles: list[int] = []
            surfaces: list[int] = []
            dates: list[pd.Timestamp] = []
            for future in future_rows:
                tokens.extend(int(token) for token in future["tokens"])
                roles.extend(int(role) for role in future["roles"])
                surfaces.extend(int(surface) for surface in future["surfaces"])
                dates.extend(pd.Timestamp(date) for date in future["dates"])
            if not tokens:
                continue
            tokens = tokens[:max_future_tokens]
            roles = roles[:max_future_tokens]
            surfaces = surfaces[:max_future_tokens]
            dates = dates[:max_future_tokens]
            idx = int(current["idx"])
            side = str(current["side"])
            target_surface_id = int(frame.at[idx, "surface_id"])
            anchor_date = pd.Timestamp(frame.at[idx, "match_date"])
            frame.at[idx, f"future_tokens_{side}"] = tokens
            frame.at[idx, f"future_roles_{side}"] = roles
            frame.at[idx, f"future_surface_flags_{side}"] = _surface_match_flags(
                surfaces, target_surface_id
            )
            frame.at[idx, f"future_recency_surface_flags_{side}"] = (
                _future_surface_recency_flags(
                    surfaces,
                    dates,
                    target_surface_id,
                    anchor_date,
                )
            )
            frame.at[idx, f"future_text_mask_{side}"] = 1.0
    return frame


def add_star_potential_targets(
    examples: pd.DataFrame,
    star_player_names: set[str] | None = None,
) -> pd.DataFrame:
    star_names = star_player_names or DEFAULT_STAR_PLAYER_NAMES
    frame = examples.copy()
    frame["future_star_label_a"] = frame["player_a_name"].isin(star_names).astype(float)
    frame["future_star_label_b"] = frame["player_b_name"].isin(star_names).astype(float)
    return frame


def exclude_player_rows(examples: pd.DataFrame, player_names: Iterable[str]) -> pd.DataFrame:
    excluded = {str(name) for name in player_names}
    if not excluded:
        return examples
    mask = examples["player_a_name"].isin(excluded) | examples["player_b_name"].isin(excluded)
    return examples.loc[~mask].reset_index(drop=True)


def _history_window_slice(
    tokens: list[int],
    roles: list[int],
    surface_flags: list[int],
    recency_surface_flags: list[int],
    start: int,
    end: int,
) -> dict[str, list[int]]:
    return {
        "tokens": tokens[start:end],
        "roles": roles[start:end],
        "surface_flags": surface_flags[start:end],
        "recency_surface_flags": recency_surface_flags[start:end],
    }


def _trim_history_view(view: dict[str, list[int]], max_view_tokens: int) -> dict[str, list[int]]:
    if len(view["tokens"]) <= max_view_tokens:
        return view
    return {key: values[-max_view_tokens:] for key, values in view.items()}


def train_text_history_cross_encoder(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    vocab_path: Path,
    output_dir: Path,
    max_history_tokens: int = 256,
    min_history_tokens: int = 8,
    start_year: int | None = 2000,
    validation_year: int = 2018,
    test_year: int = 2020,
    epochs: int = 3,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    max_examples: int | None = None,
    baseline_results_path: Path | None = Path("data/research/corrected_path/baseline_results.json"),
    contrastive_weight: float = 0.0,
    contrastive_temperature: float = 0.1,
    contrastive_grouped_batches: bool = False,
    contrastive_pairs_per_player: int = 2,
    view_pretrain_epochs: int = 0,
    view_pretrain_min_tokens: int = 4,
    view_pretrain_max_tokens: int = 128,
    view_pretrain_temperature: float = 0.2,
    view_pretrain_hard_negatives: bool = False,
    view_pretrain_early_history_weight: float = 1.0,
    summary_contrastive_weight: float = 0.0,
    summary_contrastive_temperature: float = 0.2,
    summary_pretrain_epochs: int = 0,
    summary_pretrain_freeze_encoder: bool = False,
    summary_pretrain_freeze_summary_path: bool = False,
    summary_trajectory_weight: float = 0.0,
    summary_trajectory_window_matches: int = 3,
    summary_future_profile_ranking_weight: float = 0.0,
    summary_future_profile_ranking_temperature: float = 0.2,
    summary_future_text_ranking_weight: float = 0.0,
    summary_future_text_ranking_temperature: float = 0.2,
    summary_future_text_max_tokens: int = 256,
    summary_future_text_pretrain_epochs: int = 0,
    summary_potential_weight: float = 0.0,
    summary_potential_early_only: bool = True,
    summary_potential_ranking_weight: float = 0.0,
    summary_potential_ranking_early_only: bool = True,
    target_slice_weight: float = 1.0,
    excluded_train_player_names: Iterable[str] = (),
) -> dict[str, object]:
    if target_slice_weight <= 0.0:
        raise ValueError("target_slice_weight must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab = json.loads(vocab_path.read_text())
    examples = build_text_history_examples(
        event_data_path,
        matches_path,
        match_features_path,
        max_history_tokens=max_history_tokens,
        min_history_tokens=min_history_tokens,
        start_year=start_year,
    )
    if max_examples is not None and len(examples) > max_examples:
        spread_idx = np.linspace(0, len(examples) - 1, max_examples, dtype=int)
        examples = examples.iloc[spread_idx].reset_index(drop=True)
    train, validation, test = chronological_splits(examples, validation_year, test_year)
    train_rows_before_player_exclusion = int(len(train))
    excluded_train_players = sorted({str(name) for name in excluded_train_player_names})
    train = exclude_player_rows(train, excluded_train_players)
    if train.empty or test.empty:
        raise ValueError("Text-history chronological split produced empty train or test data")
    if summary_trajectory_weight > 0.0 or summary_future_profile_ranking_weight > 0.0:
        train = add_future_trajectory_targets(train, summary_trajectory_window_matches)
    if summary_future_text_ranking_weight > 0.0 or summary_future_text_pretrain_epochs > 0:
        train = add_future_text_window_targets(
            train,
            summary_trajectory_window_matches,
            summary_future_text_max_tokens,
        )
    if summary_potential_weight > 0.0 or summary_potential_ranking_weight > 0.0:
        train = add_star_potential_targets(train)

    target_mean = float(train["target_total_points"].mean())
    target_std = float(train["target_total_points"].std() or 1.0)
    config = TextHistoryCrossEncoderConfig(
        vocab_size=max(vocab.values()) + 1,
        max_history_tokens=max_history_tokens,
    )
    model = TextHistoryCrossEncoder(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    winner_loss = nn.BCEWithLogitsLoss()
    potential_loss = nn.BCEWithLogitsLoss()
    points_loss = nn.SmoothL1Loss()

    dataset = TextHistoryMatchDataset(train)
    summary_pretrain_metrics = pretrain_sparse_summary_embeddings(
        model,
        dataset,
        train,
        optimizer,
        summary_pretrain_epochs,
        batch_size,
        contrastive_pairs_per_player,
        summary_contrastive_temperature,
    )
    summary_future_text_pretrain_metrics = pretrain_sparse_summary_future_text_windows(
        model,
        dataset,
        optimizer,
        summary_future_text_pretrain_epochs,
        batch_size,
        summary_future_text_ranking_temperature,
    )
    representation_pretrained = (
        summary_pretrain_epochs > 0 or summary_future_text_pretrain_epochs > 0
    )
    if summary_pretrain_freeze_encoder and representation_pretrained:
        freeze_sparse_summary_encoder(model)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
        )
    elif summary_pretrain_freeze_summary_path and representation_pretrained:
        freeze_sparse_summary_path(model)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
        )

    view_pretrain_metrics = pretrain_player_history_views(
        model,
        train,
        optimizer,
        view_pretrain_epochs,
        batch_size,
        view_pretrain_min_tokens,
        view_pretrain_max_tokens,
        view_pretrain_temperature,
        view_pretrain_hard_negatives,
        view_pretrain_early_history_weight,
    )

    epoch_losses = []
    epoch_task_losses = []
    epoch_contrastive_losses = []
    epoch_contrastive_rows = []
    epoch_summary_contrastive_losses = []
    epoch_summary_contrastive_rows = []
    epoch_summary_trajectory_losses = []
    epoch_summary_trajectory_rows = []
    epoch_summary_future_profile_ranking_losses = []
    epoch_summary_future_profile_ranking_rows = []
    epoch_summary_future_text_ranking_losses = []
    epoch_summary_future_text_ranking_rows = []
    epoch_summary_potential_losses = []
    epoch_summary_potential_rows = []
    epoch_summary_potential_positive_rows = []
    epoch_summary_potential_ranking_losses = []
    epoch_summary_potential_ranking_rows = []
    epoch_summary_potential_ranking_positive_rows = []
    epoch_target_slice_rows = []
    for epoch in range(epochs):
        loader = text_history_train_loader(
            dataset,
            train,
            batch_size,
            contrastive_grouped_batches
            and (contrastive_weight > 0.0 or summary_contrastive_weight > 0.0),
            contrastive_pairs_per_player,
            seed=42 + epoch,
        )
        model.train()
        losses = []
        task_losses = []
        contrastive_losses = []
        contrastive_rows = []
        summary_contrastive_losses = []
        summary_contrastive_rows = []
        summary_trajectory_losses = []
        summary_trajectory_rows = []
        summary_future_profile_ranking_losses = []
        summary_future_profile_ranking_rows = []
        summary_future_text_ranking_losses = []
        summary_future_text_ranking_rows = []
        summary_potential_losses = []
        summary_potential_rows = []
        summary_potential_positive_rows = []
        summary_potential_ranking_losses = []
        summary_potential_ranking_rows = []
        summary_potential_ranking_positive_rows = []
        target_slice_rows = []
        for batch in loader:
            optimizer.zero_grad()
            output = model(**_model_inputs(batch))
            normalized_total = (batch["total_points"] - target_mean) / target_std
            if target_slice_weight > 1.0:
                task_weights, weighted_rows = target_slice_loss_weights(
                    batch, target_slice_weight
                )
                winner_losses = F.binary_cross_entropy_with_logits(
                    output["winner_logit"], batch["winner"], reduction="none"
                )
                points_losses = F.smooth_l1_loss(
                    output["total_points"], normalized_total, reduction="none"
                )
                task_loss = (
                    (winner_losses + 0.25 * points_losses) * task_weights
                ).sum() / task_weights.sum().clamp_min(1.0)
                target_slice_rows.append(weighted_rows)
            else:
                task_loss = winner_loss(output["winner_logit"], batch["winner"]) + 0.25 * points_loss(
                    output["total_points"], normalized_total
                )
            loss = task_loss
            if contrastive_weight > 0.0:
                player_embeddings = torch.cat(
                    [
                        output["player_a_pre_cross_embedding"],
                        output["player_b_pre_cross_embedding"],
                    ],
                    dim=0,
                )
                player_names = list(batch["player_a_name"]) + list(batch["player_b_name"])
                contrastive_loss, positive_rows = same_player_contrastive_loss(
                    player_embeddings, player_names, contrastive_temperature
                )
                if positive_rows:
                    loss = loss + contrastive_weight * contrastive_loss
                    contrastive_losses.append(float(contrastive_loss.detach()))
                    contrastive_rows.append(positive_rows)
            if summary_contrastive_weight > 0.0:
                summary_embeddings = torch.cat(
                    [
                        output["player_a_summary_embedding"],
                        output["player_b_summary_embedding"],
                    ],
                    dim=0,
                )
                player_names = list(batch["player_a_name"]) + list(batch["player_b_name"])
                history_depth_buckets = torch.cat(
                    [
                        batch["history_depth_bucket_a"],
                        batch["history_depth_bucket_b"],
                    ],
                    dim=0,
                )
                summary_loss, summary_positive_rows = sparse_summary_contrastive_loss(
                    summary_embeddings,
                    player_names,
                    history_depth_buckets,
                    summary_contrastive_temperature,
                )
                if summary_positive_rows:
                    loss = loss + summary_contrastive_weight * summary_loss
                    summary_contrastive_losses.append(float(summary_loss.detach()))
                    summary_contrastive_rows.append(summary_positive_rows)
            if summary_trajectory_weight > 0.0:
                summary_trajectory_loss, summary_trajectory_positive_rows = (
                    sparse_summary_trajectory_loss(
                        output,
                        batch,
                        winner_loss,
                        points_loss,
                        target_mean,
                        target_std,
                    )
                )
                if summary_trajectory_positive_rows:
                    loss = loss + summary_trajectory_weight * summary_trajectory_loss
                    summary_trajectory_losses.append(float(summary_trajectory_loss.detach()))
                    summary_trajectory_rows.append(summary_trajectory_positive_rows)
            if summary_future_profile_ranking_weight > 0.0:
                ranking_loss, ranking_positive_rows = (
                    sparse_summary_future_profile_ranking_loss(
                        output,
                        batch,
                        target_mean,
                        target_std,
                        summary_future_profile_ranking_temperature,
                    )
                )
                if ranking_positive_rows:
                    loss = loss + summary_future_profile_ranking_weight * ranking_loss
                    summary_future_profile_ranking_losses.append(
                        float(ranking_loss.detach())
                    )
                    summary_future_profile_ranking_rows.append(ranking_positive_rows)
            if summary_future_text_ranking_weight > 0.0:
                text_ranking_loss, text_ranking_positive_rows = (
                    sparse_summary_future_text_ranking_loss(
                        model,
                        output,
                        batch,
                        summary_future_text_ranking_temperature,
                    )
                )
                if text_ranking_positive_rows:
                    loss = loss + summary_future_text_ranking_weight * text_ranking_loss
                    summary_future_text_ranking_losses.append(
                        float(text_ranking_loss.detach())
                    )
                    summary_future_text_ranking_rows.append(text_ranking_positive_rows)
            if summary_potential_weight > 0.0:
                potential_aux_loss, potential_rows, potential_positive_rows = (
                    summary_potential_loss(
                        output,
                        batch,
                        potential_loss,
                        summary_potential_early_only,
                    )
                )
                if potential_rows:
                    loss = loss + summary_potential_weight * potential_aux_loss
                    summary_potential_losses.append(float(potential_aux_loss.detach()))
                    summary_potential_rows.append(potential_rows)
                    summary_potential_positive_rows.append(potential_positive_rows)
            if summary_potential_ranking_weight > 0.0:
                ranking_aux_loss, ranking_rows, ranking_positive_rows = (
                    summary_potential_ranking_loss(
                        output,
                        batch,
                        summary_potential_ranking_early_only,
                    )
                )
                if ranking_rows:
                    loss = loss + summary_potential_ranking_weight * ranking_aux_loss
                    summary_potential_ranking_losses.append(
                        float(ranking_aux_loss.detach())
                    )
                    summary_potential_ranking_rows.append(ranking_rows)
                    summary_potential_ranking_positive_rows.append(ranking_positive_rows)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            task_losses.append(float(task_loss.detach()))
        epoch_losses.append(float(np.mean(losses)))
        epoch_task_losses.append(float(np.mean(task_losses)))
        epoch_contrastive_losses.append(
            float(np.mean(contrastive_losses)) if contrastive_losses else None
        )
        epoch_contrastive_rows.append(int(np.sum(contrastive_rows)) if contrastive_rows else 0)
        epoch_summary_contrastive_losses.append(
            float(np.mean(summary_contrastive_losses)) if summary_contrastive_losses else None
        )
        epoch_summary_contrastive_rows.append(
            int(np.sum(summary_contrastive_rows)) if summary_contrastive_rows else 0
        )
        epoch_summary_trajectory_losses.append(
            float(np.mean(summary_trajectory_losses)) if summary_trajectory_losses else None
        )
        epoch_summary_trajectory_rows.append(
            int(np.sum(summary_trajectory_rows)) if summary_trajectory_rows else 0
        )
        epoch_summary_future_profile_ranking_losses.append(
            float(np.mean(summary_future_profile_ranking_losses))
            if summary_future_profile_ranking_losses
            else None
        )
        epoch_summary_future_profile_ranking_rows.append(
            int(np.sum(summary_future_profile_ranking_rows))
            if summary_future_profile_ranking_rows
            else 0
        )
        epoch_summary_future_text_ranking_losses.append(
            float(np.mean(summary_future_text_ranking_losses))
            if summary_future_text_ranking_losses
            else None
        )
        epoch_summary_future_text_ranking_rows.append(
            int(np.sum(summary_future_text_ranking_rows))
            if summary_future_text_ranking_rows
            else 0
        )
        epoch_summary_potential_losses.append(
            float(np.mean(summary_potential_losses)) if summary_potential_losses else None
        )
        epoch_summary_potential_rows.append(
            int(np.sum(summary_potential_rows)) if summary_potential_rows else 0
        )
        epoch_summary_potential_positive_rows.append(
            int(np.sum(summary_potential_positive_rows))
            if summary_potential_positive_rows
            else 0
        )
        epoch_summary_potential_ranking_losses.append(
            float(np.mean(summary_potential_ranking_losses))
            if summary_potential_ranking_losses
            else None
        )
        epoch_summary_potential_ranking_rows.append(
            int(np.sum(summary_potential_ranking_rows))
            if summary_potential_ranking_rows
            else 0
        )
        epoch_summary_potential_ranking_positive_rows.append(
            int(np.sum(summary_potential_ranking_positive_rows))
            if summary_potential_ranking_positive_rows
            else 0
        )
        epoch_target_slice_rows.append(int(np.sum(target_slice_rows)))

    validation_metrics = (
        evaluate_text_history_cross_encoder(model, validation, target_mean, target_std, batch_size)
        if not validation.empty
        else None
    )
    test_metrics = evaluate_text_history_cross_encoder(
        model, test, target_mean, target_std, batch_size
    )
    model_path = output_dir / "text_history_cross_encoder.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(config),
            "target_mean": target_mean,
            "target_std": target_std,
            "vocab_path": str(vocab_path),
        },
        model_path,
    )
    results = {
        "name": "text_history_cross_encoder",
        "split": {
            "validation_year": validation_year,
            "test_year": test_year,
            "train_rows": int(len(train)),
            "train_rows_before_player_exclusion": train_rows_before_player_exclusion,
            "excluded_train_player_names": excluded_train_players,
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
        },
        "history": {
            "max_history_tokens": max_history_tokens,
            "min_history_tokens": min_history_tokens,
            "start_year": start_year,
        },
        "training": {
            "epochs": epochs,
            "epoch_losses": epoch_losses,
            "epoch_task_losses": epoch_task_losses,
            "contrastive_weight": contrastive_weight,
            "contrastive_temperature": contrastive_temperature,
            "contrastive_grouped_batches": contrastive_grouped_batches,
            "contrastive_pairs_per_player": contrastive_pairs_per_player,
            "epoch_contrastive_losses": epoch_contrastive_losses,
            "epoch_contrastive_positive_rows": epoch_contrastive_rows,
            "view_pretrain": view_pretrain_metrics,
            "summary_contrastive_weight": summary_contrastive_weight,
            "summary_contrastive_temperature": summary_contrastive_temperature,
            "summary_pretrain": summary_pretrain_metrics,
            "summary_pretrain_freeze_encoder": bool(summary_pretrain_freeze_encoder),
            "summary_pretrain_freeze_summary_path": bool(
                summary_pretrain_freeze_summary_path
            ),
            "epoch_summary_contrastive_losses": epoch_summary_contrastive_losses,
            "epoch_summary_contrastive_positive_rows": epoch_summary_contrastive_rows,
            "summary_trajectory_weight": summary_trajectory_weight,
            "summary_trajectory_window_matches": summary_trajectory_window_matches,
            "epoch_summary_trajectory_losses": epoch_summary_trajectory_losses,
            "epoch_summary_trajectory_rows": epoch_summary_trajectory_rows,
            "summary_future_profile_ranking_weight": summary_future_profile_ranking_weight,
            "summary_future_profile_ranking_temperature": (
                summary_future_profile_ranking_temperature
            ),
            "epoch_summary_future_profile_ranking_losses": (
                epoch_summary_future_profile_ranking_losses
            ),
            "epoch_summary_future_profile_ranking_rows": (
                epoch_summary_future_profile_ranking_rows
            ),
            "summary_future_text_ranking_weight": summary_future_text_ranking_weight,
            "summary_future_text_ranking_temperature": (
                summary_future_text_ranking_temperature
            ),
            "summary_future_text_max_tokens": summary_future_text_max_tokens,
            "summary_future_text_pretrain": summary_future_text_pretrain_metrics,
            "epoch_summary_future_text_ranking_losses": (
                epoch_summary_future_text_ranking_losses
            ),
            "epoch_summary_future_text_ranking_rows": (
                epoch_summary_future_text_ranking_rows
            ),
            "summary_potential_weight": summary_potential_weight,
            "summary_potential_early_only": bool(summary_potential_early_only),
            "epoch_summary_potential_losses": epoch_summary_potential_losses,
            "epoch_summary_potential_rows": epoch_summary_potential_rows,
            "epoch_summary_potential_positive_rows": (
                epoch_summary_potential_positive_rows
            ),
            "summary_potential_ranking_weight": summary_potential_ranking_weight,
            "summary_potential_ranking_early_only": bool(
                summary_potential_ranking_early_only
            ),
            "epoch_summary_potential_ranking_losses": (
                epoch_summary_potential_ranking_losses
            ),
            "epoch_summary_potential_ranking_rows": (
                epoch_summary_potential_ranking_rows
            ),
            "epoch_summary_potential_ranking_positive_rows": (
                epoch_summary_potential_ranking_positive_rows
            ),
            "target_slice_weight": target_slice_weight,
            "target_slice_description": (
                "Upweights train rows in reliable target slices: grass with "
                "100-499 prior points, or short/medium target match shape "
                "with 100-499 prior points."
            ),
            "epoch_target_slice_rows": epoch_target_slice_rows,
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "gbm_benchmark": load_gbm_benchmark(baseline_results_path, test_metrics),
        "model_path": str(model_path),
        "description": (
            "LM-style decoded point-history encoder with cross-attention between "
            "the two players and surface context."
        ),
    }
    (output_dir / "text_history_cross_encoder_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    return results


def build_text_history_prediction_artifacts(
    event_data_path: Path,
    matches_path: Path,
    match_features_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    max_history_tokens: int | None = None,
    min_history_tokens: int = 8,
    start_year: int | None = 2000,
    validation_year: int = 2018,
    test_year: int = 2020,
    batch_size: int = 128,
    min_slice_rows: int = 100,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model, target_mean, target_std, config = load_text_history_cross_encoder(checkpoint_path)
    examples = build_text_history_examples(
        event_data_path,
        matches_path,
        match_features_path,
        max_history_tokens=max_history_tokens or config.max_history_tokens,
        min_history_tokens=min_history_tokens,
        start_year=start_year,
    )
    train, validation, test = chronological_splits(examples, validation_year, test_year)
    prediction_frames = []
    for split_name, split_frame in (("validation", validation), ("test", test)):
        if not split_frame.empty:
            prediction_frames.append(
                predict_text_history_cross_encoder(
                    model, split_frame, target_mean, target_std, batch_size, split_name
                )
            )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    prediction_path = output_dir / "text_history_cross_encoder_predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    embedding_frames = []
    for split_name, split_frame in (("validation", validation), ("test", test)):
        if not split_frame.empty:
            embedding_frames.append(
                predict_text_history_player_embeddings(
                    model, split_frame, batch_size, split_name
                )
            )
    embeddings = pd.concat(embedding_frames, ignore_index=True)
    embedding_path = output_dir / "text_history_player_embeddings.parquet"
    embeddings.to_parquet(embedding_path, index=False)
    embedding_diagnostics = evaluate_player_embedding_diagnostics(embeddings)
    embedding_diagnostics_path = output_dir / "text_history_player_embedding_diagnostics.json"
    embedding_diagnostics_path.write_text(json.dumps(embedding_diagnostics, indent=2) + "\n")
    future_star_diagnostics = evaluate_future_star_potential(embeddings)
    future_star_diagnostics_path = output_dir / "text_history_future_star_diagnostics.json"
    future_star_diagnostics_path.write_text(json.dumps(future_star_diagnostics, indent=2) + "\n")
    heldout_star_diagnostics = evaluate_heldout_star_potential(embeddings)
    heldout_star_diagnostics_path = output_dir / "text_history_heldout_star_diagnostics.json"
    heldout_star_diagnostics_path.write_text(
        json.dumps(heldout_star_diagnostics, indent=2) + "\n"
    )
    contrastive_diagnostics = evaluate_player_identity_contrastive_diagnostics(embeddings)
    contrastive_diagnostics_path = output_dir / "text_history_contrastive_diagnostics.json"
    contrastive_diagnostics_path.write_text(
        json.dumps(contrastive_diagnostics, indent=2) + "\n"
    )
    slice_results = evaluate_text_history_slices(predictions, min_slice_rows)
    slice_path = output_dir / "text_history_cross_encoder_slice_results.json"
    slice_path.write_text(json.dumps(slice_results, indent=2) + "\n")
    metadata = {
        "name": "text_history_cross_encoder_predictions",
        "prediction_path": str(prediction_path),
        "player_embedding_path": str(embedding_path),
        "player_embedding_diagnostics_path": str(embedding_diagnostics_path),
        "future_star_diagnostics_path": str(future_star_diagnostics_path),
        "heldout_star_diagnostics_path": str(heldout_star_diagnostics_path),
        "contrastive_diagnostics_path": str(contrastive_diagnostics_path),
        "slice_results_path": str(slice_path),
        "rows": int(len(predictions)),
        "player_embedding_rows": int(len(embeddings)),
        "splits": {
            "validation": int((predictions["split"] == "validation").sum()),
            "test": int((predictions["split"] == "test").sum()),
        },
        "description": "Per-row predictions and slice diagnostics for the decoded point-history cross-attention model.",
    }
    (output_dir / "text_history_cross_encoder_prediction_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return metadata


def load_text_history_cross_encoder(
    checkpoint_path: Path,
) -> tuple[TextHistoryCrossEncoder, float, float, TextHistoryCrossEncoderConfig]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = TextHistoryCrossEncoderConfig(**checkpoint["config"])
    model = TextHistoryCrossEncoder(config)
    load_result = model.load_state_dict(checkpoint["model_state"], strict=False)
    if any(
        key.startswith(
            (
                "history_depth_embedding",
                "sparse_winner_head",
                "sparse_winner_gate",
            )
        )
        for key in load_result.missing_keys
    ):
        model.sparse_history_enabled = False
    if any(key.startswith("cold_start_prior") for key in load_result.missing_keys):
        model.cold_start_prior_enabled = False
    if any(key.startswith(("summary_", "sparse_summary")) for key in load_result.missing_keys):
        model.sparse_summary_enabled = False
    model.eval()
    return model, float(checkpoint["target_mean"]), float(checkpoint["target_std"]), config


def predict_text_history_cross_encoder(
    model: TextHistoryCrossEncoder,
    examples: pd.DataFrame,
    target_mean: float,
    target_std: float,
    batch_size: int,
    split_name: str,
) -> pd.DataFrame:
    loader = DataLoader(
        TextHistoryMatchDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_text_history_matches,
    )
    probabilities = []
    base_probabilities = []
    sparse_probabilities = []
    sparse_gates = []
    cold_start_gates_a = []
    cold_start_gates_b = []
    summary_gates_a = []
    summary_gates_b = []
    total_predictions = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            output = model(**_model_inputs(batch))
            probabilities.extend(torch.sigmoid(output["winner_logit"]).cpu().numpy().tolist())
            base_probabilities.extend(
                torch.sigmoid(output["base_winner_logit"]).cpu().numpy().tolist()
            )
            sparse_probabilities.extend(
                torch.sigmoid(output["sparse_winner_logit"]).cpu().numpy().tolist()
            )
            sparse_gates.extend(output["sparse_winner_gate"].cpu().numpy().tolist())
            cold_start_gates_a.extend(output["cold_start_gate_a"].cpu().numpy().tolist())
            cold_start_gates_b.extend(output["cold_start_gate_b"].cpu().numpy().tolist())
            summary_gates_a.extend(output["summary_gate_a"].cpu().numpy().tolist())
            summary_gates_b.extend(output["summary_gate_b"].cpu().numpy().tolist())
            total_predictions.extend(
                (output["total_points"].cpu().numpy() * target_std + target_mean).tolist()
            )
    frame = examples[
        [
            "match_id",
            "match_date",
            "year",
            "player_a_name",
            "player_b_name",
            "surface",
            "history_a_tokens",
            "history_b_tokens",
            "history_a_points",
            "history_b_points",
            "winner_is_a",
            "target_total_points",
        ]
    ].copy()
    frame["split"] = split_name
    frame["winner_probability"] = probabilities
    frame["base_winner_probability"] = base_probabilities
    frame["sparse_winner_probability"] = sparse_probabilities
    frame["sparse_winner_gate"] = sparse_gates
    frame["cold_start_gate_a"] = cold_start_gates_a
    frame["cold_start_gate_b"] = cold_start_gates_b
    frame["summary_gate_a"] = summary_gates_a
    frame["summary_gate_b"] = summary_gates_b
    frame["winner_prediction"] = (frame["winner_probability"] >= 0.5).astype(int)
    frame["predicted_total_points"] = total_predictions
    frame["winner_correct"] = frame["winner_prediction"] == frame["winner_is_a"].astype(int)
    frame["total_points_absolute_error"] = (
        frame["predicted_total_points"] - frame["target_total_points"]
    ).abs()
    frame["min_history_points"] = frame[["history_a_points", "history_b_points"]].min(axis=1)
    frame["complexity_bucket"] = pd.cut(
        frame["target_total_points"],
        bins=[-np.inf, 80, 120, np.inf],
        labels=["short", "medium", "long"],
    ).astype(str)
    frame["history_depth_bucket"] = pd.cut(
        frame["min_history_points"],
        bins=[-np.inf, 99, 499, 1999, np.inf],
        labels=["0-99", "100-499", "500-1999", "2000+"],
    ).astype(str)
    return frame


def predict_text_history_player_embeddings(
    model: TextHistoryCrossEncoder,
    examples: pd.DataFrame,
    batch_size: int,
    split_name: str,
) -> pd.DataFrame:
    loader = DataLoader(
        TextHistoryMatchDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_text_history_matches,
    )
    embeddings_a = []
    embeddings_b = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            output = model(**_model_inputs(batch))
            embeddings_a.append(output["player_a_embedding"].cpu().numpy())
            embeddings_b.append(output["player_b_embedding"].cpu().numpy())
    matrix_a = np.vstack(embeddings_a) if embeddings_a else np.empty((0, 0))
    matrix_b = np.vstack(embeddings_b) if embeddings_b else np.empty((0, 0))
    frame = examples.reset_index(drop=True)
    rows = []
    for side, matrix in (("a", matrix_a), ("b", matrix_b)):
        is_a = side == "a"
        side_rows = pd.DataFrame(
            {
                "match_id": frame["match_id"],
                "match_date": frame["match_date"],
                "year": frame["year"],
                "split": split_name,
                "player_name": frame["player_a_name" if is_a else "player_b_name"],
                "opponent_name": frame["player_b_name" if is_a else "player_a_name"],
                "player_side": side,
                "surface": frame["surface"],
                "history_tokens": frame["history_a_tokens" if is_a else "history_b_tokens"],
                "history_points": frame["history_a_points" if is_a else "history_b_points"],
                "winner_is_a": frame["winner_is_a"],
                "player_won": frame["winner_is_a"].astype(int)
                if is_a
                else 1 - frame["winner_is_a"].astype(int),
                "target_total_points": frame["target_total_points"],
            }
        )
        for dim in range(matrix.shape[1]):
            side_rows[f"emb_{dim}"] = matrix[:, dim]
        rows.append(side_rows)
    embeddings = pd.concat(rows, ignore_index=True)
    embeddings["match_date"] = pd.to_datetime(embeddings["match_date"])
    return embeddings.sort_values(["match_date", "match_id", "player_side"]).reset_index(
        drop=True
    )


def evaluate_player_embedding_diagnostics(
    embeddings: pd.DataFrame,
    star_player_names: set[str] | None = None,
) -> dict[str, object]:
    star_names = star_player_names or DEFAULT_STAR_PLAYER_NAMES
    embedding_columns = [column for column in embeddings.columns if column.startswith("emb_")]
    if not embedding_columns:
        return {
            "rows": int(len(embeddings)),
            "star_player_names": sorted(star_names),
            "reason": "No embedding columns were available.",
        }
    scored = _star_proximity_scores(embeddings, embedding_columns, star_names)
    scored_rows = scored.dropna(subset=["nearest_prior_star_similarity"])
    latest_non_star = (
        scored[~scored["player_name"].isin(star_names)]
        .sort_values(["match_date", "match_id"])
        .groupby("player_name", as_index=False)
        .tail(1)
    )
    latest_non_star = latest_non_star.dropna(subset=["nearest_prior_star_similarity"])
    top_candidates = latest_non_star.nlargest(20, "nearest_prior_star_similarity")
    top_candidate_rows = top_candidates[
        [
            "player_name",
            "match_date",
            "split",
            "surface",
            "history_points",
            "nearest_prior_star_name",
            "nearest_prior_star_similarity",
        ]
    ].copy()
    top_candidate_rows["match_date"] = top_candidate_rows["match_date"].astype(str)
    split_summary = {}
    for split_name, group in scored_rows.groupby("split"):
        split_summary[str(split_name)] = {
            "rows": int(len(group)),
            "mean_nearest_prior_star_similarity": float(
                group["nearest_prior_star_similarity"].mean()
            ),
            "median_nearest_prior_star_similarity": float(
                group["nearest_prior_star_similarity"].median()
            ),
        }
    return {
        "rows": int(len(embeddings)),
        "embedding_dimensions": int(len(embedding_columns)),
        "star_player_names": sorted(star_names),
        "star_embedding_rows": int(embeddings["player_name"].isin(star_names).sum()),
        "time_safe_note": (
            "Nearest-star similarity uses only star embeddings observed before the "
            "candidate row in chronological order. This is exploratory and not a "
            "leave-star-out evaluation."
        ),
        "rows_with_prior_star_reference": int(len(scored_rows)),
        "split_summary": split_summary,
        "top_non_star_latest_rows": top_candidate_rows.to_dict(orient="records"),
    }


def evaluate_future_star_potential(
    embeddings: pd.DataFrame,
    star_player_names: set[str] | None = None,
    early_history_points: int = 500,
) -> dict[str, object]:
    star_names = star_player_names or DEFAULT_STAR_PLAYER_NAMES
    embedding_columns = [column for column in embeddings.columns if column.startswith("emb_")]
    if not embedding_columns:
        return {
            "rows": int(len(embeddings)),
            "star_player_names": sorted(star_names),
            "reason": "No embedding columns were available.",
        }
    scored = _star_proximity_scores(embeddings, embedding_columns, star_names)
    scored["future_star_label"] = scored["player_name"].isin(star_names).astype(int)
    scored_rows = scored.dropna(subset=["nearest_prior_star_similarity"]).copy()
    latest_rows = (
        scored_rows.sort_values(["match_date", "match_id"])
        .groupby("player_name", as_index=False)
        .tail(1)
    )
    early_rows = scored_rows[scored_rows["history_points"] <= early_history_points]
    return {
        "rows": int(len(embeddings)),
        "scored_rows": int(len(scored_rows)),
        "star_player_names": sorted(star_names),
        "early_history_points": int(early_history_points),
        "time_safe_note": (
            "Scores use only known-star embeddings observed before the candidate row, "
            "and never use the same player's prior star embedding as that player's "
            "reference. This is a leave-star-out-style diagnostic over existing "
            "embeddings, not a retrained star-excluded representation model."
        ),
        "all_rows": _future_star_metrics(scored_rows),
        "latest_player_rows": _future_star_metrics(latest_rows),
        "early_history_rows": _future_star_metrics(early_rows),
        "top_scored_rows": _future_star_top_rows(scored_rows, 20),
    }


def evaluate_heldout_star_potential(
    embeddings: pd.DataFrame,
    star_player_names: set[str] | None = None,
    folds: int = 5,
    early_history_points: int = 500,
) -> dict[str, object]:
    star_names = star_player_names or DEFAULT_STAR_PLAYER_NAMES
    embedding_columns = [column for column in embeddings.columns if column.startswith("emb_")]
    if not embedding_columns:
        return {
            "rows": int(len(embeddings)),
            "star_player_names": sorted(star_names),
            "reason": "No embedding columns were available.",
        }
    available_stars = sorted(set(embeddings["player_name"]) & star_names)
    fold_count = min(folds, len(available_stars))
    if fold_count < 2:
        return {
            "rows": int(len(embeddings)),
            "star_player_names": sorted(star_names),
            "available_star_player_names": available_stars,
            "reason": "At least two available star players are required for held-out folds.",
        }
    fold_results = []
    for fold_idx in range(fold_count):
        heldout_stars = {
            star_name
            for idx, star_name in enumerate(available_stars)
            if idx % fold_count == fold_idx
        }
        reference_stars = set(available_stars) - heldout_stars
        scored = _star_proximity_scores(embeddings, embedding_columns, reference_stars)
        scored["future_star_label"] = scored["player_name"].isin(heldout_stars).astype(int)
        candidate_mask = scored["player_name"].isin(heldout_stars) | ~scored[
            "player_name"
        ].isin(star_names)
        scored_rows = scored[candidate_mask].dropna(
            subset=["nearest_prior_star_similarity"]
        )
        latest_rows = (
            scored_rows.sort_values(["match_date", "match_id"])
            .groupby("player_name", as_index=False)
            .tail(1)
        )
        early_rows = scored_rows[scored_rows["history_points"] <= early_history_points]
        fold_results.append(
            {
                "fold": fold_idx,
                "heldout_star_player_names": sorted(heldout_stars),
                "reference_star_count": len(reference_stars),
                "all_rows": _future_star_metrics(scored_rows),
                "latest_player_rows": _future_star_metrics(latest_rows),
                "early_history_rows": _future_star_metrics(early_rows),
                "top_scored_rows": _future_star_top_rows(scored_rows, 10),
            }
        )
    return {
        "rows": int(len(embeddings)),
        "folds": fold_count,
        "star_player_names": sorted(star_names),
        "available_star_player_names": available_stars,
        "early_history_points": int(early_history_points),
        "time_safe_note": (
            "Each fold withholds a subset of known stars from the reference anchor set. "
            "Positive rows are held-out stars; reference-star rows are excluded from "
            "candidate scoring in that fold. Embeddings are still from the already "
            "trained matchup model, so this is stricter than raw proximity but not "
            "a retrained star-excluded representation."
        ),
        "macro_average": _macro_fold_metrics(fold_results),
        "fold_results": fold_results,
    }


def evaluate_player_identity_contrastive_diagnostics(
    embeddings: pd.DataFrame,
    min_prior_players: int = 10,
) -> dict[str, object]:
    embedding_columns = [column for column in embeddings.columns if column.startswith("emb_")]
    if not embedding_columns:
        return {
            "rows": int(len(embeddings)),
            "reason": "No embedding columns were available.",
        }
    sort_columns = [
        column
        for column in ("match_date", "match_id", "player_side")
        if column in embeddings.columns
    ]
    frame = embeddings.sort_values(sort_columns).copy() if sort_columns else embeddings.copy()
    prior_by_player: dict[str, np.ndarray] = {}
    records = []
    for _, row in frame.iterrows():
        player_name = str(row["player_name"])
        vector = row[embedding_columns].to_numpy(dtype=float)
        if player_name in prior_by_player and len(prior_by_player) >= min_prior_players:
            similarities = {
                name: _cosine_similarity(vector, prior_vector)
                for name, prior_vector in prior_by_player.items()
            }
            ranked = sorted(similarities.items(), key=lambda item: item[1], reverse=True)
            rank = next(
                idx for idx, (name, _) in enumerate(ranked, start=1) if name == player_name
            )
            same_similarity = similarities[player_name]
            nearest_negative_name, nearest_negative_similarity = next(
                (name, similarity) for name, similarity in ranked if name != player_name
            )
            records.append(
                {
                    "player_name": player_name,
                    "match_date": str(row.get("match_date")),
                    "split": row.get("split"),
                    "surface": row.get("surface"),
                    "history_points": int(row.get("history_points", 0)),
                    "same_player_similarity": float(same_similarity),
                    "nearest_negative_name": nearest_negative_name,
                    "nearest_negative_similarity": float(nearest_negative_similarity),
                    "similarity_margin": float(
                        same_similarity - nearest_negative_similarity
                    ),
                    "same_player_rank": int(rank),
                    "candidate_players": int(len(ranked)),
                }
            )
        prior_by_player[player_name] = vector
    scored = pd.DataFrame(records)
    if scored.empty:
        return {
            "rows": int(len(embeddings)),
            "scored_rows": 0,
            "min_prior_players": int(min_prior_players),
            "reason": "No rows had both a prior same-player embedding and enough prior players.",
        }
    return {
        "rows": int(len(embeddings)),
        "scored_rows": int(len(scored)),
        "min_prior_players": int(min_prior_players),
        "unique_players_scored": int(scored["player_name"].nunique()),
        "time_safe_note": (
            "Each query row is compared only with the latest prior embedding for each "
            "player. The positive candidate is the same player's prior embedding; "
            "negative candidates are prior embeddings from other players."
        ),
        "overall": _contrastive_metrics(scored),
        "by_split": {
            str(split_name): _contrastive_metrics(group)
            for split_name, group in scored.groupby("split")
        },
        "by_history_bucket": {
            bucket: _contrastive_metrics(group)
            for bucket, group in scored.assign(
                history_bucket=pd.cut(
                    scored["history_points"],
                    bins=[-np.inf, 99, 499, 1999, np.inf],
                    labels=["0-99", "100-499", "500-1999", "2000+"],
                ).astype(str)
            ).groupby("history_bucket")
        },
        "worst_margins": _contrastive_margin_rows(scored, ascending=True),
        "best_margins": _contrastive_margin_rows(scored, ascending=False),
    }


def _contrastive_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    return {
        "rows": int(len(frame)),
        "top1_accuracy": float((frame["same_player_rank"] == 1).mean()),
        "top5_accuracy": float((frame["same_player_rank"] <= 5).mean()),
        "mean_reciprocal_rank": float((1.0 / frame["same_player_rank"]).mean()),
        "mean_same_player_similarity": float(frame["same_player_similarity"].mean()),
        "mean_nearest_negative_similarity": float(
            frame["nearest_negative_similarity"].mean()
        ),
        "mean_similarity_margin": float(frame["similarity_margin"].mean()),
        "median_similarity_margin": float(frame["similarity_margin"].median()),
    }


def _contrastive_margin_rows(
    frame: pd.DataFrame, limit: int = 20, ascending: bool = True
) -> list[dict[str, object]]:
    columns = [
        "player_name",
        "match_date",
        "split",
        "surface",
        "history_points",
        "same_player_similarity",
        "nearest_negative_name",
        "nearest_negative_similarity",
        "similarity_margin",
        "same_player_rank",
        "candidate_players",
    ]
    rows = frame.sort_values("similarity_margin", ascending=ascending).head(limit)
    return rows[columns].to_dict(orient="records")


def text_history_train_loader(
    dataset: TextHistoryMatchDataset,
    examples: pd.DataFrame,
    batch_size: int,
    contrastive_grouped_batches: bool,
    contrastive_pairs_per_player: int,
    seed: int,
) -> DataLoader:
    if contrastive_grouped_batches:
        batches = build_player_grouped_batch_indices(
            examples,
            batch_size=batch_size,
            pairs_per_player=contrastive_pairs_per_player,
            seed=seed,
        )
        return DataLoader(dataset, batch_sampler=batches, collate_fn=collate_text_history_matches)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_text_history_matches,
    )


def build_player_grouped_batch_indices(
    examples: pd.DataFrame,
    batch_size: int,
    pairs_per_player: int = 2,
    seed: int = 42,
) -> list[list[int]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if pairs_per_player < 2:
        raise ValueError("pairs_per_player must be at least 2")
    frame = examples.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    all_indices = np.arange(len(frame))
    player_to_indices: defaultdict[str, list[int]] = defaultdict(list)
    for idx, row in frame.iterrows():
        player_to_indices[str(row["player_a_name"])].append(idx)
        player_to_indices[str(row["player_b_name"])].append(idx)
    eligible_players = [
        player for player, indices in player_to_indices.items() if len(set(indices)) >= pairs_per_player
    ]
    if not eligible_players:
        shuffled = rng.permutation(all_indices).tolist()
        return [
            shuffled[start : start + batch_size]
            for start in range(0, len(shuffled), batch_size)
            if shuffled[start : start + batch_size]
        ]
    batch_count = max(1, int(np.ceil(len(frame) / batch_size)))
    players_per_batch = max(1, batch_size // pairs_per_player)
    batches = []
    for _ in range(batch_count):
        batch: list[int] = []
        selected_players = rng.choice(
            eligible_players,
            size=min(players_per_batch, len(eligible_players)),
            replace=False,
        )
        for player in selected_players:
            candidate_indices = np.asarray(sorted(set(player_to_indices[str(player)])))
            chosen = rng.choice(
                candidate_indices,
                size=min(pairs_per_player, len(candidate_indices)),
                replace=False,
            )
            for idx in chosen.tolist():
                if idx not in batch:
                    batch.append(int(idx))
        if len(batch) < batch_size:
            fillers = rng.permutation(all_indices).tolist()
            for idx in fillers:
                if idx not in batch:
                    batch.append(int(idx))
                    if len(batch) >= batch_size:
                        break
        rng.shuffle(batch)
        batches.append(batch[:batch_size])
    return batches


def pretrain_sparse_summary_embeddings(
    model: TextHistoryCrossEncoder,
    dataset: TextHistoryMatchDataset,
    examples: pd.DataFrame,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    batch_size: int,
    pairs_per_player: int,
    temperature: float,
) -> dict[str, object]:
    if epochs <= 0:
        return {
            "enabled": False,
            "epochs": 0,
            "epoch_losses": [],
            "epoch_positive_rows": [],
        }
    epoch_losses = []
    epoch_positive_rows = []
    for epoch in range(epochs):
        loader = text_history_train_loader(
            dataset,
            examples,
            batch_size,
            contrastive_grouped_batches=True,
            contrastive_pairs_per_player=pairs_per_player,
            seed=20_000 + epoch,
        )
        model.train()
        losses = []
        positive_rows = []
        for batch in loader:
            optimizer.zero_grad()
            output = model(**_model_inputs(batch))
            summary_embeddings = torch.cat(
                [
                    output["player_a_summary_embedding"],
                    output["player_b_summary_embedding"],
                ],
                dim=0,
            )
            player_names = list(batch["player_a_name"]) + list(batch["player_b_name"])
            history_depth_buckets = torch.cat(
                [
                    batch["history_depth_bucket_a"],
                    batch["history_depth_bucket_b"],
                ],
                dim=0,
            )
            loss, batch_positive_rows = sparse_summary_contrastive_loss(
                summary_embeddings,
                player_names,
                history_depth_buckets,
                temperature,
            )
            if not batch_positive_rows:
                continue
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            positive_rows.append(batch_positive_rows)
        epoch_losses.append(float(np.mean(losses)) if losses else None)
        epoch_positive_rows.append(int(np.sum(positive_rows)) if positive_rows else 0)
    return {
        "enabled": True,
        "epochs": int(epochs),
        "temperature": float(temperature),
        "pairs_per_player": int(pairs_per_player),
        "epoch_losses": epoch_losses,
        "epoch_positive_rows": epoch_positive_rows,
    }


def pretrain_sparse_summary_future_text_windows(
    model: TextHistoryCrossEncoder,
    dataset: TextHistoryMatchDataset,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    batch_size: int,
    temperature: float,
) -> dict[str, object]:
    if epochs <= 0:
        return {
            "enabled": False,
            "epochs": 0,
            "epoch_losses": [],
            "epoch_positive_rows": [],
        }
    epoch_losses = []
    epoch_positive_rows = []
    for epoch in range(epochs):
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_text_history_matches,
        )
        model.train()
        losses = []
        positive_rows = []
        for batch in loader:
            optimizer.zero_grad()
            output = model(**_model_inputs(batch))
            loss, batch_positive_rows = sparse_summary_future_text_ranking_loss(
                model,
                output,
                batch,
                temperature,
            )
            if not batch_positive_rows:
                continue
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            positive_rows.append(batch_positive_rows)
        epoch_losses.append(float(np.mean(losses)) if losses else None)
        epoch_positive_rows.append(int(np.sum(positive_rows)) if positive_rows else 0)
    return {
        "enabled": True,
        "epochs": int(epochs),
        "temperature": float(temperature),
        "epoch_losses": epoch_losses,
        "epoch_positive_rows": epoch_positive_rows,
    }


def freeze_sparse_summary_encoder(model: TextHistoryCrossEncoder) -> None:
    modules = [
        model.token_embedding,
        model.role_embedding,
        model.history_surface_embedding,
        model.recency_surface_embedding,
        model.position_embedding,
        model.surface_embedding,
        model.age_embedding,
        model.height_embedding,
        model.hand_embedding,
        model.season_embedding,
        model.round_embedding,
        model.tour_embedding,
        model.history_depth_embedding,
        model.country_embedding,
        model.history_encoder,
        model.summary_attention,
        model.summary_norm,
        model.summary_delta,
        model.summary_gate,
    ]
    model.summary_queries.requires_grad = False
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = False


def freeze_sparse_summary_path(model: TextHistoryCrossEncoder) -> None:
    model.summary_queries.requires_grad = False
    modules = [
        model.summary_attention,
        model.summary_norm,
        model.summary_delta,
        model.summary_gate,
    ]
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = False


def build_hard_negative_view_batch_indices(
    view_pairs: pd.DataFrame,
    batch_size: int,
    seed: int = 42,
) -> list[list[int]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    frame = view_pairs.reset_index(drop=True)
    if frame.empty:
        return []
    rng = np.random.default_rng(seed)
    all_indices = np.arange(len(frame))
    group_to_indices: defaultdict[tuple[int, int, int, int], list[int]] = defaultdict(list)
    for idx, row in frame.iterrows():
        key = (
            int(row["surface_id"]),
            int(row["tour_id"]),
            int(row["hand"]),
            int(row["history_depth_bucket"]),
        )
        group_to_indices[key].append(idx)
    eligible_groups = [
        indices
        for indices in group_to_indices.values()
        if len(indices) >= 2 and frame.iloc[indices]["player_name"].nunique() >= 2
    ]
    if not eligible_groups:
        shuffled = rng.permutation(all_indices).tolist()
        return [
            shuffled[start : start + batch_size]
            for start in range(0, len(shuffled), batch_size)
            if shuffled[start : start + batch_size]
        ]
    batch_count = max(1, int(np.ceil(len(frame) / batch_size)))
    batches = []
    for _ in range(batch_count):
        group_indices = list(eligible_groups[int(rng.integers(0, len(eligible_groups)))])
        rng.shuffle(group_indices)
        batch = _one_row_per_player_first(frame, group_indices, batch_size)
        if len(batch) < batch_size:
            same_context_fillers = [idx for idx in group_indices if idx not in batch]
            rng.shuffle(same_context_fillers)
            for idx in same_context_fillers:
                batch.append(int(idx))
                if len(batch) >= batch_size:
                    break
        if len(batch) < batch_size:
            fillers = rng.permutation(all_indices).tolist()
            for idx in fillers:
                if idx not in batch:
                    batch.append(int(idx))
                    if len(batch) >= batch_size:
                        break
        rng.shuffle(batch)
        batches.append(batch[:batch_size])
    return batches


def _one_row_per_player_first(
    frame: pd.DataFrame, indices: list[int], batch_size: int
) -> list[int]:
    batch = []
    seen_players = set()
    for idx in indices:
        player_name = str(frame.iloc[idx]["player_name"])
        if player_name in seen_players:
            continue
        batch.append(int(idx))
        seen_players.add(player_name)
        if len(batch) >= batch_size:
            break
    return batch


def batch_has_hard_negative_context(batch: dict[str, object]) -> bool:
    player_names = list(batch["player_name"])
    surface_ids = batch["surface_id"].tolist()
    tour_ids = batch["tour_id"].tolist()
    hands = batch["hand"].tolist()
    history_depth_buckets = batch["history_depth_bucket"].tolist()
    for left_idx in range(len(player_names)):
        for right_idx in range(left_idx + 1, len(player_names)):
            if player_names[left_idx] == player_names[right_idx]:
                continue
            if (
                surface_ids[left_idx] == surface_ids[right_idx]
                and tour_ids[left_idx] == tour_ids[right_idx]
                and hands[left_idx] == hands[right_idx]
                and history_depth_buckets[left_idx] == history_depth_buckets[right_idx]
            ):
                return True
    return False


def pretrain_player_history_views(
    model: TextHistoryCrossEncoder,
    examples: pd.DataFrame,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    batch_size: int,
    min_view_tokens: int,
    max_view_tokens: int,
    temperature: float,
    hard_negatives: bool = False,
    early_history_weight: float = 1.0,
) -> dict[str, object]:
    if early_history_weight <= 0:
        raise ValueError("early_history_weight must be positive")
    if epochs <= 0:
        return {
            "enabled": False,
            "epochs": 0,
            "rows": 0,
            "epoch_losses": [],
            "epoch_positive_rows": [],
            "hard_negatives": bool(hard_negatives),
            "early_history_weight": float(early_history_weight),
            "epoch_hard_negative_batches": [],
            "epoch_weighted_positive_rows": [],
        }
    view_pairs = build_player_history_view_pairs(
        examples,
        min_view_tokens=min_view_tokens,
        max_view_tokens=max_view_tokens,
    )
    if view_pairs.empty:
        return {
            "enabled": True,
            "epochs": int(epochs),
            "rows": 0,
            "epoch_losses": [],
            "epoch_positive_rows": [],
            "hard_negatives": bool(hard_negatives),
            "early_history_weight": float(early_history_weight),
            "epoch_hard_negative_batches": [],
            "epoch_weighted_positive_rows": [],
        }
    dataset = PlayerHistoryViewDataset(view_pairs)
    epoch_losses = []
    epoch_positive_rows = []
    epoch_hard_negative_batches = []
    epoch_weighted_positive_rows = []
    for epoch in range(epochs):
        if hard_negatives:
            batches = build_hard_negative_view_batch_indices(
                view_pairs,
                batch_size=batch_size,
                seed=10_000 + epoch,
            )
            loader = DataLoader(
                dataset,
                batch_sampler=batches,
                collate_fn=collate_player_history_views,
            )
        else:
            batches = []
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_player_history_views,
                generator=torch.Generator().manual_seed(10_000 + epoch),
            )
        model.train()
        losses = []
        positive_rows = []
        hard_negative_batches = 0
        weighted_positive_rows = []
        for batch in loader:
            if hard_negatives and batch_has_hard_negative_context(batch):
                hard_negative_batches += 1
            optimizer.zero_grad()
            left_embeddings = model.encode_player_state(
                batch["tokens_left"],
                batch["roles_left"],
                batch["surface_flags_left"],
                batch["recency_surface_flags_left"],
                batch["mask_left"],
                batch["age_bucket"],
                batch["height_bucket"],
                batch["hand"],
                batch["history_depth_bucket"],
            )
            right_embeddings = model.encode_player_state(
                batch["tokens_right"],
                batch["roles_right"],
                batch["surface_flags_right"],
                batch["recency_surface_flags_right"],
                batch["mask_right"],
                batch["age_bucket"],
                batch["height_bucket"],
                batch["hand"],
                batch["history_depth_bucket"],
            )
            loss, batch_positive_rows = paired_player_view_contrastive_loss(
                left_embeddings,
                right_embeddings,
                list(batch["player_name"]),
                temperature,
                history_depth_buckets=batch["history_depth_bucket"],
                early_history_weight=early_history_weight,
            )
            if batch_positive_rows:
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
                positive_rows.append(batch_positive_rows)
                weighted_positive_rows.append(
                    float(
                        history_depth_contrastive_weights(
                            batch["history_depth_bucket"], early_history_weight
                        ).sum()
                    )
                )
        epoch_losses.append(float(np.mean(losses)) if losses else None)
        epoch_positive_rows.append(int(np.sum(positive_rows)) if positive_rows else 0)
        epoch_hard_negative_batches.append(int(hard_negative_batches))
        epoch_weighted_positive_rows.append(float(np.sum(weighted_positive_rows)))
    return {
        "enabled": True,
        "epochs": int(epochs),
        "rows": int(len(view_pairs)),
        "min_view_tokens": int(min_view_tokens),
        "max_view_tokens": int(max_view_tokens),
        "temperature": float(temperature),
        "hard_negatives": bool(hard_negatives),
        "early_history_weight": float(early_history_weight),
        "epoch_losses": epoch_losses,
        "epoch_positive_rows": epoch_positive_rows,
        "epoch_hard_negative_batches": epoch_hard_negative_batches,
        "epoch_weighted_positive_rows": epoch_weighted_positive_rows,
    }


def paired_player_view_contrastive_loss(
    left_embeddings: torch.Tensor,
    right_embeddings: torch.Tensor,
    player_names: list[str],
    temperature: float = 0.2,
    history_depth_buckets: torch.Tensor | None = None,
    early_history_weight: float = 1.0,
) -> tuple[torch.Tensor, int]:
    if left_embeddings.shape != right_embeddings.shape:
        raise ValueError("left_embeddings and right_embeddings must have the same shape")
    if left_embeddings.shape[0] != len(player_names):
        raise ValueError("embeddings and player_names must have the same length")
    if left_embeddings.shape[0] < 1:
        return left_embeddings.sum() * 0.0, 0
    left = F.normalize(left_embeddings, dim=1)
    right = F.normalize(right_embeddings, dim=1)
    logits = left @ right.T / temperature
    name_to_label = {name: idx for idx, name in enumerate(dict.fromkeys(player_names))}
    labels = torch.tensor([name_to_label[name] for name in player_names], device=logits.device)
    positive_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    row_weights = history_depth_contrastive_weights(
        history_depth_buckets, early_history_weight, device=logits.device
    )
    left_to_right = _multi_positive_contrastive_direction(logits, positive_mask, row_weights)
    right_to_left = _multi_positive_contrastive_direction(
        logits.T, positive_mask.T, row_weights
    )
    return (left_to_right + right_to_left) * 0.5, int(positive_mask.any(dim=1).sum().item())


def history_depth_contrastive_weights(
    history_depth_buckets: torch.Tensor | None,
    early_history_weight: float,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    if history_depth_buckets is None:
        return None
    weights = torch.ones_like(history_depth_buckets, dtype=torch.float32, device=device)
    early_rows = history_depth_buckets.to(device=device) <= 1
    weights = torch.where(
        early_rows,
        torch.full_like(weights, float(early_history_weight)),
        weights,
    )
    return weights


def target_slice_loss_weights(
    batch: dict[str, object], target_slice_weight: float
) -> tuple[torch.Tensor, int]:
    weights = torch.ones_like(batch["winner"], dtype=torch.float32)
    if target_slice_weight <= 1.0:
        return weights, 0
    history_bucket = torch.minimum(
        batch["history_depth_bucket_a"], batch["history_depth_bucket_b"]
    )
    target_rows = (history_bucket == 1) & (
        (batch["surface"] == _surface_id("Grass")) | (batch["total_points"] <= 120.0)
    )
    weights = torch.where(
        target_rows,
        torch.full_like(weights, float(target_slice_weight)),
        weights,
    )
    return weights, int(target_rows.sum().item())


def _multi_positive_contrastive_direction(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
    row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    valid_rows = positive_mask.any(dim=1)
    if not bool(valid_rows.any()):
        return logits.sum() * 0.0
    positive_logits = logits.masked_fill(~positive_mask, float("-inf"))
    log_positive = torch.logsumexp(positive_logits[valid_rows], dim=1)
    log_all = torch.logsumexp(logits[valid_rows], dim=1)
    losses = -(log_positive - log_all)
    if row_weights is None:
        return losses.mean()
    weights = row_weights[valid_rows]
    return (losses * weights).sum() / weights.sum().clamp_min(1e-6)


def same_player_contrastive_loss(
    player_embeddings: torch.Tensor,
    player_names: list[str],
    temperature: float = 0.1,
) -> tuple[torch.Tensor, int]:
    if player_embeddings.shape[0] != len(player_names):
        raise ValueError("player_embeddings and player_names must have the same length")
    if player_embeddings.shape[0] < 2:
        return player_embeddings.sum() * 0.0, 0
    normalized = F.normalize(player_embeddings, dim=1)
    logits = normalized @ normalized.T / temperature
    name_to_label = {name: idx for idx, name in enumerate(dict.fromkeys(player_names))}
    labels = torch.tensor(
        [name_to_label[name] for name in player_names], device=player_embeddings.device
    )
    same_player = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(len(player_names), dtype=torch.bool, device=player_embeddings.device)
    positive_mask = same_player & ~eye
    valid_rows = positive_mask.any(dim=1)
    if not bool(valid_rows.any()):
        return player_embeddings.sum() * 0.0, 0
    logits_without_self = logits.masked_fill(eye, float("-inf"))
    positive_logits = logits.masked_fill(~positive_mask, float("-inf"))
    log_positive = torch.logsumexp(positive_logits[valid_rows], dim=1)
    log_all = torch.logsumexp(logits_without_self[valid_rows], dim=1)
    return -(log_positive - log_all).mean(), int(valid_rows.sum().item())


def sparse_summary_contrastive_loss(
    summary_embeddings: torch.Tensor,
    player_names: list[str],
    history_depth_buckets: torch.Tensor,
    temperature: float = 0.2,
) -> tuple[torch.Tensor, int]:
    if summary_embeddings.shape[0] != len(player_names):
        raise ValueError("summary_embeddings and player_names must have the same length")
    if summary_embeddings.shape[0] != history_depth_buckets.shape[0]:
        raise ValueError("summary_embeddings and history_depth_buckets must have the same length")
    sparse_rows = history_depth_buckets.to(device=summary_embeddings.device) <= 1
    if not bool(sparse_rows.any()):
        return summary_embeddings.sum() * 0.0, 0
    sparse_names = [
        player_name for player_name, keep in zip(player_names, sparse_rows.cpu().tolist()) if keep
    ]
    sparse_embeddings = summary_embeddings[sparse_rows]
    return same_player_contrastive_loss(sparse_embeddings, sparse_names, temperature)


def sparse_summary_trajectory_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, object],
    winner_loss: nn.Module,
    points_loss: nn.Module,
    target_mean: float,
    target_std: float,
) -> tuple[torch.Tensor, int]:
    sparse_a = batch["history_depth_bucket_a"] <= 1
    sparse_b = batch["history_depth_bucket_b"] <= 1
    future_mask_a = batch["future_trajectory_mask_a"] > 0.0
    future_mask_b = batch["future_trajectory_mask_b"] > 0.0
    valid_a = sparse_a & future_mask_a
    valid_b = sparse_b & future_mask_b
    winner_targets = torch.cat(
        [batch["future_win_rate_a"], batch["future_win_rate_b"]], dim=0
    )
    winner_logits = torch.cat(
        [output["summary_winner_logit_a"], output["summary_winner_logit_b"]], dim=0
    )
    total_targets = torch.cat(
        [batch["future_total_points_a"], batch["future_total_points_b"]], dim=0
    )
    total_targets = (total_targets - float(target_mean)) / float(target_std)
    total_predictions = torch.cat(
        [output["summary_total_points_a"], output["summary_total_points_b"]], dim=0
    )
    valid_rows = torch.cat([valid_a, valid_b], dim=0)
    if not bool(valid_rows.any()):
        return winner_logits.sum() * 0.0, 0
    sparse_winner_loss = winner_loss(
        winner_logits[valid_rows], winner_targets[valid_rows]
    )
    sparse_points_loss = points_loss(
        total_predictions[valid_rows], total_targets[valid_rows]
    )
    return sparse_winner_loss + 0.25 * sparse_points_loss, int(valid_rows.sum().item())


def sparse_summary_future_profile_ranking_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, object],
    target_mean: float,
    target_std: float,
    temperature: float = 0.2,
) -> tuple[torch.Tensor, int]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    sparse_a = batch["history_depth_bucket_a"] <= 1
    sparse_b = batch["history_depth_bucket_b"] <= 1
    future_mask_a = batch["future_trajectory_mask_a"] > 0.0
    future_mask_b = batch["future_trajectory_mask_b"] > 0.0
    valid_rows = torch.cat([sparse_a & future_mask_a, sparse_b & future_mask_b], dim=0)
    query = torch.stack(
        [
            torch.cat([output["summary_winner_logit_a"], output["summary_winner_logit_b"]]),
            torch.cat([output["summary_total_points_a"], output["summary_total_points_b"]]),
        ],
        dim=1,
    )
    future_win_rate = torch.cat(
        [batch["future_win_rate_a"], batch["future_win_rate_b"]], dim=0
    ).to(device=query.device)
    future_points = torch.cat(
        [batch["future_total_points_a"], batch["future_total_points_b"]], dim=0
    ).to(device=query.device)
    future_win_logit = torch.logit(future_win_rate.clamp(0.01, 0.99))
    future_points = (future_points - float(target_mean)) / float(target_std)
    target = torch.stack([future_win_logit, future_points], dim=1)
    if int(valid_rows.sum().item()) < 2:
        return query.sum() * 0.0, 0
    query = F.normalize(query[valid_rows], dim=1)
    target = F.normalize(target[valid_rows], dim=1)
    logits = query @ target.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return loss, int(logits.shape[0])


def sparse_summary_future_text_ranking_loss(
    model: TextHistoryCrossEncoder,
    output: dict[str, torch.Tensor],
    batch: dict[str, object],
    temperature: float = 0.2,
) -> tuple[torch.Tensor, int]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    sparse_a = batch["history_depth_bucket_a"] <= 1
    sparse_b = batch["history_depth_bucket_b"] <= 1
    valid_a = sparse_a & (batch["future_text_mask_a"] > 0.0) & (
        batch["future_mask_a"].sum(dim=1) > 0.0
    )
    valid_b = sparse_b & (batch["future_text_mask_b"] > 0.0) & (
        batch["future_mask_b"].sum(dim=1) > 0.0
    )
    valid_rows = torch.cat([valid_a, valid_b], dim=0)
    query = torch.cat(
        [output["player_a_summary_embedding"], output["player_b_summary_embedding"]],
        dim=0,
    )
    future = torch.cat(
        [
            _encode_future_text_window(model, batch, "a"),
            _encode_future_text_window(model, batch, "b"),
        ],
        dim=0,
    )
    if int(valid_rows.sum().item()) < 2:
        return query.sum() * 0.0, 0
    query = F.normalize(query[valid_rows], dim=1)
    future = F.normalize(future[valid_rows], dim=1)
    logits = query @ future.T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return loss, int(logits.shape[0])


def summary_potential_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, object],
    potential_loss: nn.Module,
    early_only: bool = True,
) -> tuple[torch.Tensor, int, int]:
    logits = torch.cat(
        [output["summary_potential_logit_a"], output["summary_potential_logit_b"]],
        dim=0,
    )
    labels = torch.cat(
        [batch["future_star_label_a"], batch["future_star_label_b"]],
        dim=0,
    ).to(device=logits.device)
    if early_only:
        valid_rows = torch.cat(
            [
                batch["history_depth_bucket_a"] <= 1,
                batch["history_depth_bucket_b"] <= 1,
            ],
            dim=0,
        ).to(device=logits.device)
    else:
        valid_rows = torch.ones_like(labels, dtype=torch.bool, device=logits.device)
    if not bool(valid_rows.any()):
        return logits.sum() * 0.0, 0, 0
    return (
        potential_loss(logits[valid_rows], labels[valid_rows]),
        int(valid_rows.sum().item()),
        int(labels[valid_rows].sum().item()),
    )


def summary_potential_ranking_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, object],
    early_only: bool = True,
) -> tuple[torch.Tensor, int, int]:
    logits = torch.cat(
        [output["summary_potential_logit_a"], output["summary_potential_logit_b"]],
        dim=0,
    )
    labels = torch.cat(
        [batch["future_star_label_a"], batch["future_star_label_b"]],
        dim=0,
    ).to(device=logits.device)
    if early_only:
        valid_rows = torch.cat(
            [
                batch["history_depth_bucket_a"] <= 1,
                batch["history_depth_bucket_b"] <= 1,
            ],
            dim=0,
        ).to(device=logits.device)
    else:
        valid_rows = torch.ones_like(labels, dtype=torch.bool, device=logits.device)
    logits = logits[valid_rows]
    labels = labels[valid_rows]
    positives = logits[labels > 0.5]
    negatives = logits[labels <= 0.5]
    positive_rows = int(positives.numel())
    if not positive_rows or not int(negatives.numel()):
        return logits.sum() * 0.0, 0, positive_rows
    return (
        F.softplus(-(positives[:, None] - negatives[None, :])).mean(),
        int(logits.numel()),
        positive_rows,
    )


def _encode_future_text_window(
    model: TextHistoryCrossEncoder,
    batch: dict[str, torch.Tensor],
    side: str,
) -> torch.Tensor:
    encoded = model.encode_history(
        batch[f"future_tokens_{side}"],
        batch[f"future_roles_{side}"],
        batch[f"future_surface_flags_{side}"],
        batch[f"future_recency_surface_flags_{side}"],
        batch[f"future_mask_{side}"],
    )
    return model.pool_history(
        encoded,
        batch[f"future_mask_{side}"],
        batch[f"future_recency_surface_flags_{side}"],
    )


def _macro_fold_metrics(
    fold_results: list[dict[str, object]]
) -> dict[str, dict[str, float | int | None]]:
    macro = {}
    for metric_key in ("all_rows", "latest_player_rows", "early_history_rows"):
        metrics = [fold[metric_key] for fold in fold_results]
        metric_names = set().union(*(metric.keys() for metric in metrics))
        macro[metric_key] = {}
        for name in sorted(metric_names):
            values = [metric[name] for metric in metrics if metric.get(name) is not None]
            if not values:
                macro[metric_key][name] = None
            elif name.endswith("_rows") or name == "rows":
                macro[metric_key][name] = int(round(float(np.mean(values))))
            else:
                macro[metric_key][name] = float(np.mean(values))
    return macro


def _future_star_metrics(frame: pd.DataFrame) -> dict[str, float | int | None]:
    if frame.empty:
        return {
            "rows": 0,
            "positive_rows": 0,
            "negative_rows": 0,
            "positive_rate": None,
            "roc_auc": None,
            "average_precision": None,
            "top_decile_positive_rate": None,
            "top_decile_lift": None,
        }
    labels = frame["future_star_label"].astype(int)
    scores = frame["nearest_prior_star_similarity"].astype(float)
    positive_rows = int(labels.sum())
    negative_rows = int((1 - labels).sum())
    positive_rate = float(labels.mean())
    roc_auc = float(roc_auc_score(labels, scores)) if positive_rows and negative_rows else None
    average_precision = (
        float(average_precision_score(labels, scores)) if positive_rows else None
    )
    top_n = max(1, int(np.ceil(len(frame) * 0.1)))
    top_positive_rate = float(
        frame.nlargest(top_n, "nearest_prior_star_similarity")["future_star_label"].mean()
    )
    return {
        "rows": int(len(frame)),
        "positive_rows": positive_rows,
        "negative_rows": negative_rows,
        "positive_rate": positive_rate,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "top_decile_positive_rate": top_positive_rate,
        "top_decile_lift": top_positive_rate / positive_rate if positive_rate else None,
    }


def _future_star_top_rows(frame: pd.DataFrame, limit: int) -> list[dict[str, object]]:
    if frame.empty:
        return []
    columns = [
        "player_name",
        "match_date",
        "split",
        "surface",
        "history_points",
        "future_star_label",
        "nearest_prior_star_name",
        "nearest_prior_star_similarity",
    ]
    top_rows = frame.nlargest(limit, "nearest_prior_star_similarity")[columns].copy()
    top_rows["match_date"] = top_rows["match_date"].astype(str)
    return top_rows.to_dict(orient="records")


def _star_proximity_scores(
    embeddings: pd.DataFrame, embedding_columns: list[str], star_names: set[str]
) -> pd.DataFrame:
    sort_columns = [
        column
        for column in ("match_date", "match_id", "player_side")
        if column in embeddings.columns
    ]
    scored = embeddings.sort_values(sort_columns).copy() if sort_columns else embeddings.copy()
    nearest_names = []
    nearest_similarities = []
    prior_star_embeddings: dict[str, np.ndarray] = {}
    for _, row in scored.iterrows():
        vector = row[embedding_columns].to_numpy(dtype=float)
        best_name = None
        best_similarity = np.nan
        for star_name, star_vector in prior_star_embeddings.items():
            if star_name == row["player_name"]:
                continue
            similarity = _cosine_similarity(vector, star_vector)
            if np.isnan(best_similarity) or similarity > best_similarity:
                best_name = star_name
                best_similarity = similarity
        nearest_names.append(best_name)
        nearest_similarities.append(float(best_similarity) if not np.isnan(best_similarity) else np.nan)
        if row["player_name"] in star_names:
            prior_star_embeddings[str(row["player_name"])] = vector
    scored["nearest_prior_star_name"] = nearest_names
    scored["nearest_prior_star_similarity"] = nearest_similarities
    return scored


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return float("nan")
    return float(np.dot(left, right) / denominator)


def evaluate_text_history_slices(
    predictions: pd.DataFrame, min_rows: int = 100
) -> dict[str, object]:
    return {
        "min_rows": min_rows,
        "overall": _prediction_metrics(predictions),
        "slices": {
            "surface": _slice_metrics(predictions, "surface", min_rows),
            "history_depth_bucket": _slice_metrics(
                predictions, "history_depth_bucket", min_rows
            ),
            "complexity_bucket": _slice_metrics(predictions, "complexity_bucket", min_rows),
        },
        "intersections": {
            "surface_history_depth_complexity": _intersection_slice_metrics(
                predictions,
                ["surface", "history_depth_bucket", "complexity_bucket"],
                min_rows,
            ),
            "target_architecture_slices": {
                "grass_100_499_short_medium": _filtered_slice_metrics(
                    predictions,
                    min_rows,
                    surface=["Grass"],
                    history_depth_bucket=["100-499"],
                    complexity_bucket=["short", "medium"],
                ),
                "grass_100_499": _filtered_slice_metrics(
                    predictions,
                    min_rows,
                    surface=["Grass"],
                    history_depth_bucket=["100-499"],
                ),
                "short_medium_100_499": _filtered_slice_metrics(
                    predictions,
                    min_rows,
                    history_depth_bucket=["100-499"],
                    complexity_bucket=["short", "medium"],
                ),
            },
        },
    }


def _slice_metrics(
    predictions: pd.DataFrame, column: str, min_rows: int
) -> dict[str, dict[str, float]]:
    rows = {}
    for value, group in predictions.groupby(column, dropna=False):
        if len(group) >= min_rows:
            rows[str(value)] = _prediction_metrics(group)
    return rows


def _intersection_slice_metrics(
    predictions: pd.DataFrame, columns: list[str], min_rows: int
) -> dict[str, dict[str, float]]:
    rows = {}
    for values, group in predictions.groupby(columns, dropna=False):
        if len(group) < min_rows:
            continue
        key = "|".join(str(value) for value in values)
        rows[key] = _prediction_metrics(group)
    return rows


def _filtered_slice_metrics(
    predictions: pd.DataFrame, min_rows: int, **filters: list[str]
) -> dict[str, object]:
    frame = predictions
    for column, values in filters.items():
        frame = frame[frame[column].isin(values)]
    result: dict[str, object] = {
        "filters": filters,
        "rows": int(len(frame)),
        "min_rows": int(min_rows),
        "included": bool(len(frame) >= min_rows),
    }
    result["metrics"] = _prediction_metrics(frame) if len(frame) >= min_rows else None
    return result


def _prediction_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    return {
        "rows": float(len(predictions)),
        "winner_accuracy": float(
            accuracy_score(predictions["winner_is_a"].astype(int), predictions["winner_prediction"])
        ),
        "winner_log_loss": float(
            log_loss(
                predictions["winner_is_a"].astype(int),
                predictions["winner_probability"],
                labels=[0, 1],
            )
        ),
        "winner_brier": float(
            brier_score_loss(
                predictions["winner_is_a"].astype(int), predictions["winner_probability"]
            )
        ),
        "winner_roc_auc": _safe_auc(
            predictions["winner_is_a"].astype(int), predictions["winner_probability"].to_numpy()
        ),
        "total_points_mae": float(predictions["total_points_absolute_error"].mean()),
    }


def evaluate_text_history_cross_encoder(
    model: TextHistoryCrossEncoder,
    examples: pd.DataFrame,
    target_mean: float,
    target_std: float,
    batch_size: int = 128,
) -> dict[str, float]:
    loader = DataLoader(
        TextHistoryMatchDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_text_history_matches,
    )
    winners = []
    probabilities = []
    totals = []
    total_predictions = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            output = model(**_model_inputs(batch))
            probabilities.extend(torch.sigmoid(output["winner_logit"]).cpu().numpy().tolist())
            total_predictions.extend(
                (output["total_points"].cpu().numpy() * target_std + target_mean).tolist()
            )
            winners.extend(batch["winner"].cpu().numpy().tolist())
            totals.extend(batch["total_points"].cpu().numpy().tolist())
    y_true = np.asarray(winners, dtype=int)
    y_prob = np.asarray(probabilities)
    y_pred = (y_prob >= 0.5).astype(int)
    total_true = np.asarray(totals)
    total_pred = np.asarray(total_predictions)
    return {
        "winner_accuracy": float(accuracy_score(y_true, y_pred)),
        "winner_log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "winner_brier": float(brier_score_loss(y_true, y_prob)),
        "winner_roc_auc": _safe_auc(y_true, y_prob),
        "total_points_mae": float(mean_absolute_error(total_true, total_pred)),
        "total_points_rmse": float(mean_squared_error(total_true, total_pred) ** 0.5),
    }


def chronological_splits(
    examples: pd.DataFrame, validation_year: int, test_year: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = examples[examples["year"] < validation_year]
    validation = examples[
        (examples["year"] >= validation_year) & (examples["year"] < test_year)
    ]
    test = examples[examples["year"] >= test_year]
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def collate_text_history_matches(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
    max_len = max(
        1,
        max(max(len(item["tokens_a"]), len(item["tokens_b"])) for item in batch),
    )
    max_future_len = max(
        1,
        max(
            max(len(item.get("future_tokens_a", [])), len(item.get("future_tokens_b", [])))
            for item in batch
        ),
    )
    tokens_a, roles_a, mask_a = _pad_side(batch, "a", max_len)
    tokens_b, roles_b, mask_b = _pad_side(batch, "b", max_len)
    future_tokens_a, future_roles_a, future_mask_a = _pad_future_side(
        batch, "a", max_future_len
    )
    future_tokens_b, future_roles_b, future_mask_b = _pad_future_side(
        batch, "b", max_future_len
    )
    surface_flags_a = _pad_surface_flags(batch, "a", max_len)
    surface_flags_b = _pad_surface_flags(batch, "b", max_len)
    recency_surface_flags_a = _pad_recency_surface_flags(batch, "a", max_len)
    recency_surface_flags_b = _pad_recency_surface_flags(batch, "b", max_len)
    return {
        "tokens_a": tokens_a,
        "roles_a": roles_a,
        "surface_flags_a": surface_flags_a,
        "recency_surface_flags_a": recency_surface_flags_a,
        "mask_a": mask_a,
        "tokens_b": tokens_b,
        "roles_b": roles_b,
        "surface_flags_b": surface_flags_b,
        "recency_surface_flags_b": recency_surface_flags_b,
        "mask_b": mask_b,
        "surface": torch.tensor([item["surface"] for item in batch], dtype=torch.long),
        "age_bucket_a": _long_tensor_from_items(batch, "age_bucket_a"),
        "age_bucket_b": _long_tensor_from_items(batch, "age_bucket_b"),
        "height_bucket_a": _long_tensor_from_items(batch, "height_bucket_a"),
        "height_bucket_b": _long_tensor_from_items(batch, "height_bucket_b"),
        "hand_a": _long_tensor_from_items(batch, "hand_a", HAND_UNKNOWN),
        "hand_b": _long_tensor_from_items(batch, "hand_b", HAND_UNKNOWN),
        "history_depth_bucket_a": _long_tensor_from_items(batch, "history_depth_bucket_a"),
        "history_depth_bucket_b": _long_tensor_from_items(batch, "history_depth_bucket_b"),
        "season": _long_tensor_from_items(batch, "season"),
        "round": _long_tensor_from_items(batch, "round"),
        "tour": _long_tensor_from_items(batch, "tour"),
        "same_country": _long_tensor_from_items(batch, "same_country"),
        "winner": torch.tensor([item["winner"] for item in batch], dtype=torch.float32),
        "total_points": torch.tensor(
            [item["total_points"] for item in batch], dtype=torch.float32
        ),
        "future_win_rate_a": _float_tensor_from_items(batch, "future_win_rate_a"),
        "future_win_rate_b": _float_tensor_from_items(batch, "future_win_rate_b"),
        "future_total_points_a": _float_tensor_from_items(batch, "future_total_points_a"),
        "future_total_points_b": _float_tensor_from_items(batch, "future_total_points_b"),
        "future_trajectory_mask_a": _float_tensor_from_items(
            batch, "future_trajectory_mask_a"
        ),
        "future_trajectory_mask_b": _float_tensor_from_items(
            batch, "future_trajectory_mask_b"
        ),
        "future_tokens_a": future_tokens_a,
        "future_roles_a": future_roles_a,
        "future_surface_flags_a": _pad_future_flags(
            batch, "future_surface_flags_a", max_future_len
        ),
        "future_recency_surface_flags_a": _pad_future_flags(
            batch, "future_recency_surface_flags_a", max_future_len
        ),
        "future_mask_a": future_mask_a,
        "future_tokens_b": future_tokens_b,
        "future_roles_b": future_roles_b,
        "future_surface_flags_b": _pad_future_flags(
            batch, "future_surface_flags_b", max_future_len
        ),
        "future_recency_surface_flags_b": _pad_future_flags(
            batch, "future_recency_surface_flags_b", max_future_len
        ),
        "future_mask_b": future_mask_b,
        "future_text_mask_a": _float_tensor_from_items(batch, "future_text_mask_a"),
        "future_text_mask_b": _float_tensor_from_items(batch, "future_text_mask_b"),
        "future_star_label_a": _float_tensor_from_items(batch, "future_star_label_a"),
        "future_star_label_b": _float_tensor_from_items(batch, "future_star_label_b"),
        "player_a_name": [str(item.get("player_a_name", "")) for item in batch],
        "player_b_name": [str(item.get("player_b_name", "")) for item in batch],
    }


def collate_player_history_views(batch: list[dict[str, object]]) -> dict[str, object]:
    max_len = max(
        1,
        max(max(len(item["tokens_left"]), len(item["tokens_right"])) for item in batch),
    )
    tokens_left, roles_left, mask_left = _pad_named_view(batch, "left", max_len)
    tokens_right, roles_right, mask_right = _pad_named_view(batch, "right", max_len)
    return {
        "tokens_left": tokens_left,
        "roles_left": roles_left,
        "surface_flags_left": _pad_named_flags(batch, "surface_flags_left", max_len),
        "recency_surface_flags_left": _pad_named_flags(
            batch, "recency_surface_flags_left", max_len
        ),
        "mask_left": mask_left,
        "tokens_right": tokens_right,
        "roles_right": roles_right,
        "surface_flags_right": _pad_named_flags(batch, "surface_flags_right", max_len),
        "recency_surface_flags_right": _pad_named_flags(
            batch, "recency_surface_flags_right", max_len
        ),
        "mask_right": mask_right,
        "age_bucket": _long_tensor_from_items(batch, "age_bucket"),
        "height_bucket": _long_tensor_from_items(batch, "height_bucket"),
        "hand": _long_tensor_from_items(batch, "hand", HAND_UNKNOWN),
        "surface_id": _long_tensor_from_items(batch, "surface_id"),
        "tour_id": _long_tensor_from_items(batch, "tour_id"),
        "history_depth_bucket": _long_tensor_from_items(batch, "history_depth_bucket"),
        "player_name": [str(item.get("player_name", "")) for item in batch],
    }


def _pad_named_view(
    batch: list[dict[str, object]], view_name: str, max_len: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    token_tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    role_tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.float32)
    for row_idx, item in enumerate(batch):
        tokens = list(item[f"tokens_{view_name}"])[-max_len:]
        roles = list(item[f"roles_{view_name}"])[-max_len:]
        length = len(tokens)
        if length:
            token_tensor[row_idx, :length] = torch.tensor(tokens, dtype=torch.long)
            role_tensor[row_idx, :length] = torch.tensor(roles, dtype=torch.long)
            mask[row_idx, :length] = 1.0
    return token_tensor, role_tensor, mask


def _pad_named_flags(
    batch: list[dict[str, object]], key: str, max_len: int
) -> torch.Tensor:
    tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    for row_idx, item in enumerate(batch):
        flags = list(item[key])[-max_len:]
        if flags:
            tensor[row_idx, : len(flags)] = torch.tensor(flags, dtype=torch.long)
    return tensor


def _pad_side(
    batch: list[dict[str, object]], side: str, max_len: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    token_tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    role_tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.float32)
    for row_idx, item in enumerate(batch):
        tokens = list(item[f"tokens_{side}"])[-max_len:]
        roles = list(item[f"roles_{side}"])[-max_len:]
        length = len(tokens)
        if length:
            token_tensor[row_idx, :length] = torch.tensor(tokens, dtype=torch.long)
            role_tensor[row_idx, :length] = torch.tensor(roles, dtype=torch.long)
            mask[row_idx, :length] = 1.0
    return token_tensor, role_tensor, mask


def _pad_future_side(
    batch: list[dict[str, object]], side: str, max_len: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    token_tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    role_tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    mask = torch.zeros((len(batch), max_len), dtype=torch.float32)
    for row_idx, item in enumerate(batch):
        tokens = list(item.get(f"future_tokens_{side}", []))[:max_len]
        roles = list(item.get(f"future_roles_{side}", []))[:max_len]
        length = min(len(tokens), len(roles))
        if length:
            token_tensor[row_idx, :length] = torch.tensor(tokens[:length], dtype=torch.long)
            role_tensor[row_idx, :length] = torch.tensor(roles[:length], dtype=torch.long)
            mask[row_idx, :length] = 1.0
    return token_tensor, role_tensor, mask


def _pad_future_flags(
    batch: list[dict[str, object]], key: str, max_len: int
) -> torch.Tensor:
    tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    for row_idx, item in enumerate(batch):
        flags = list(item.get(key, []))[:max_len]
        if flags:
            tensor[row_idx, : len(flags)] = torch.tensor(flags, dtype=torch.long)
    return tensor


def _long_tensor_from_items(
    batch: list[dict[str, object]], key: str, default: int = 0
) -> torch.Tensor:
    return torch.tensor([int(item.get(key, default)) for item in batch], dtype=torch.long)


def _float_tensor_from_items(
    batch: list[dict[str, object]], key: str, default: float = 0.0
) -> torch.Tensor:
    return torch.tensor([float(item.get(key, default)) for item in batch], dtype=torch.float32)


def _model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "tokens_a": batch["tokens_a"],
        "roles_a": batch["roles_a"],
        "surface_flags_a": batch["surface_flags_a"],
        "recency_surface_flags_a": batch["recency_surface_flags_a"],
        "mask_a": batch["mask_a"],
        "tokens_b": batch["tokens_b"],
        "roles_b": batch["roles_b"],
        "surface_flags_b": batch["surface_flags_b"],
        "recency_surface_flags_b": batch["recency_surface_flags_b"],
        "mask_b": batch["mask_b"],
        "surface": batch["surface"],
        "age_bucket_a": batch["age_bucket_a"],
        "age_bucket_b": batch["age_bucket_b"],
        "height_bucket_a": batch["height_bucket_a"],
        "height_bucket_b": batch["height_bucket_b"],
        "hand_a": batch["hand_a"],
        "hand_b": batch["hand_b"],
        "history_depth_bucket_a": batch["history_depth_bucket_a"],
        "history_depth_bucket_b": batch["history_depth_bucket_b"],
        "season": batch["season"],
        "round": batch["round"],
        "tour": batch["tour"],
        "same_country": batch["same_country"],
    }


def _append_event_tokens(
    history: dict[str, deque[int] | int],
    token_ids: Iterable[int],
    role: int,
    surface_id: int,
    match_date: pd.Timestamp,
) -> None:
    tokens = list(token_ids) if isinstance(token_ids, Iterable) else []
    for token_id in tokens:
        history["tokens"].append(int(token_id))
        history["roles"].append(role)
        history["surfaces"].append(surface_id)
        history["dates"].append(match_date)
    history["points"] = int(history["points"]) + 1


def _player_match_token_view(events: pd.DataFrame, player_name: str) -> dict[str, list[object]]:
    view: dict[str, list[object]] = {
        "tokens": [],
        "roles": [],
        "surfaces": [],
        "dates": [],
    }
    if events.empty:
        return view
    for _, event in events.iterrows():
        role = None
        if str(event.get("server_name")) == player_name:
            role = ROLE_SERVER
        elif str(event.get("returner_name")) == player_name:
            role = ROLE_RETURNER
        if role is None:
            continue
        token_ids = event.get("token_ids", [])
        tokens = list(token_ids) if isinstance(token_ids, Iterable) else []
        surface_id = _surface_id(event.get("surface"))
        match_date = pd.Timestamp(event["match_date"])
        for token_id in tokens:
            view["tokens"].append(int(token_id))
            view["roles"].append(role)
            view["surfaces"].append(surface_id)
            view["dates"].append(match_date)
    return view


def _pad_surface_flags(
    batch: list[dict[str, object]], side: str, max_len: int
) -> torch.Tensor:
    flag_tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    for row_idx, item in enumerate(batch):
        flags = list(item[f"surface_flags_{side}"])[-max_len:]
        if flags:
            flag_tensor[row_idx, : len(flags)] = torch.tensor(flags, dtype=torch.long)
    return flag_tensor


def _pad_recency_surface_flags(
    batch: list[dict[str, object]], side: str, max_len: int
) -> torch.Tensor:
    flag_tensor = torch.zeros((len(batch), max_len), dtype=torch.long)
    for row_idx, item in enumerate(batch):
        flags = list(item[f"recency_surface_flags_{side}"])[-max_len:]
        if flags:
            flag_tensor[row_idx, : len(flags)] = torch.tensor(flags, dtype=torch.long)
    return flag_tensor


def _surface_match_flags(surfaces: Iterable[int], target_surface_id: int) -> list[int]:
    return [1 if int(surface) == target_surface_id else 2 for surface in surfaces]


def _surface_recency_flags(
    surfaces: Iterable[int],
    dates: Iterable[pd.Timestamp],
    target_surface_id: int,
    target_date: pd.Timestamp,
) -> list[int]:
    flags = []
    for surface, history_date in zip(surfaces, dates, strict=True):
        same_surface_offset = 0 if int(surface) == target_surface_id else 4
        flags.append(1 + same_surface_offset + _recency_bucket(history_date, target_date))
    return flags


def _future_surface_recency_flags(
    surfaces: Iterable[int],
    dates: Iterable[pd.Timestamp],
    target_surface_id: int,
    anchor_date: pd.Timestamp,
) -> list[int]:
    flags = []
    for surface, future_date in zip(surfaces, dates, strict=True):
        same_surface_offset = 0 if int(surface) == target_surface_id else 4
        flags.append(1 + same_surface_offset + _recency_bucket(anchor_date, future_date))
    return flags


def _recency_bucket(history_date: pd.Timestamp, target_date: pd.Timestamp) -> int:
    if pd.isna(history_date) or pd.isna(target_date):
        return 3
    days = max(0, int((pd.Timestamp(target_date) - pd.Timestamp(history_date)).days))
    if days <= 90:
        return 0
    if days <= 365:
        return 1
    if days <= 1095:
        return 2
    return 3


def _surface_id(value: object) -> int:
    return {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}.get(str(value), 4)


def _history_depth_bucket_id(history_points: int) -> int:
    if history_points < 100:
        return 0
    if history_points < 500:
        return 1
    if history_points < 2000:
        return 2
    return 3


def _age_bucket(value: object) -> int:
    age = _to_float(value)
    if age is None:
        return 0
    if age < 22:
        return 1
    if age < 26:
        return 2
    if age < 30:
        return 3
    if age < 34:
        return 4
    if age < 38:
        return 5
    return 6


def _height_bucket(value: object) -> int:
    height = _to_float(value)
    if height is None:
        return 0
    if height < 170:
        return 1
    if height < 180:
        return 2
    if height < 190:
        return 3
    if height < 200:
        return 4
    return 5


def _hand_id(value: object) -> int:
    hand = _to_float(value)
    if hand is None:
        return HAND_UNKNOWN
    hand_id = int(hand)
    return hand_id if hand_id in (0, 1, 2) else HAND_UNKNOWN


def _season_id(value: object) -> int:
    if value is None or pd.isna(value):
        return 0
    date = pd.Timestamp(value)
    if pd.isna(date):
        return 0
    return 1 + (int(date.month) - 1) // 3


def _round_id(value: object) -> int:
    text = str(value).strip().upper()
    if text.startswith("Q"):
        return 1
    if text in {"PQ", "PO", "BR", "RR"}:
        return 1
    return {
        "R128": 2,
        "R64": 3,
        "R32": 4,
        "R16": 5,
        "QF": 6,
        "SF": 7,
        "F": 8,
    }.get(text, 0)


def _tour_id(value: object) -> int:
    text = str(value).strip().lower()
    if text == "m":
        return 1
    if text == "w":
        return 2
    return 0


def _same_country_id(value: object) -> int:
    number = _to_float(value)
    return int(number == 1.0)


def _to_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(number):
        return None
    return number


def _safe_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float | None:
    if len(set(y_true.tolist())) < 2:
        return None
    return float(roc_auc_score(y_true, probabilities))


def load_gbm_benchmark(
    baseline_results_path: Path | None, text_history_metrics: dict[str, float]
) -> dict[str, object] | None:
    if baseline_results_path is None or not baseline_results_path.exists():
        return None
    baseline = json.loads(baseline_results_path.read_text())
    rows = {}
    for name, evaluation in baseline.get("evaluations", {}).items():
        winner = evaluation["winner"]
        total_points = evaluation["total_points"]
        rows[name] = {
            "accuracy": winner["accuracy"],
            "roc_auc": winner["roc_auc"],
            "log_loss": winner["log_loss"],
            "brier": winner["brier"],
            "total_points_mae": total_points["mae"],
            "delta_text_minus_gbm": {
                "accuracy": text_history_metrics["winner_accuracy"] - winner["accuracy"],
                "roc_auc": _delta_optional(text_history_metrics["winner_roc_auc"], winner["roc_auc"]),
                "log_loss": text_history_metrics["winner_log_loss"] - winner["log_loss"],
                "brier": text_history_metrics["winner_brier"] - winner["brier"],
                "total_points_mae": (
                    text_history_metrics["total_points_mae"] - total_points["mae"]
                ),
            },
        }
    return {
        "baseline_results_path": str(baseline_results_path),
        "comparison_note": "Positive accuracy/roc_auc deltas are better; negative log_loss/brier/MAE deltas are better.",
        "models": rows,
    }


def _delta_optional(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a decoded point-history cross-attention matchup model."
    )
    parser.add_argument(
        "--event-data",
        type=Path,
        default=Path("data/research/corrected_path/event_encoder_points.parquet"),
    )
    parser.add_argument(
        "--matches",
        type=Path,
        default=Path("data/datasets/tis_dataset/matches.parquet"),
    )
    parser.add_argument(
        "--match-features",
        type=Path,
        default=Path("data/research/corrected_path/time_safe_match_features.parquet"),
    )
    parser.add_argument(
        "--vocab", type=Path, default=Path("data/research/corrected_path/event_vocab.json")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/research/corrected_path")
    )
    parser.add_argument("--max-history-tokens", type=int, default=256)
    parser.add_argument("--min-history-tokens", type=int, default=8)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--validation-year", type=int, default=2018)
    parser.add_argument("--test-year", type=int, default=2020)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--contrastive-weight", type=float, default=0.0)
    parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--contrastive-grouped-batches", action="store_true")
    parser.add_argument("--contrastive-pairs-per-player", type=int, default=2)
    parser.add_argument("--view-pretrain-epochs", type=int, default=0)
    parser.add_argument("--view-pretrain-min-tokens", type=int, default=4)
    parser.add_argument("--view-pretrain-max-tokens", type=int, default=128)
    parser.add_argument("--view-pretrain-temperature", type=float, default=0.2)
    parser.add_argument("--view-pretrain-hard-negatives", action="store_true")
    parser.add_argument("--view-pretrain-early-history-weight", type=float, default=1.0)
    parser.add_argument("--summary-contrastive-weight", type=float, default=0.0)
    parser.add_argument("--summary-contrastive-temperature", type=float, default=0.2)
    parser.add_argument("--summary-pretrain-epochs", type=int, default=0)
    parser.add_argument("--summary-pretrain-freeze-encoder", action="store_true")
    parser.add_argument("--summary-pretrain-freeze-summary-path", action="store_true")
    parser.add_argument("--summary-trajectory-weight", type=float, default=0.0)
    parser.add_argument("--summary-trajectory-window-matches", type=int, default=3)
    parser.add_argument("--summary-future-profile-ranking-weight", type=float, default=0.0)
    parser.add_argument(
        "--summary-future-profile-ranking-temperature", type=float, default=0.2
    )
    parser.add_argument("--summary-future-text-ranking-weight", type=float, default=0.0)
    parser.add_argument("--summary-future-text-ranking-temperature", type=float, default=0.2)
    parser.add_argument("--summary-future-text-max-tokens", type=int, default=256)
    parser.add_argument("--summary-future-text-pretrain-epochs", type=int, default=0)
    parser.add_argument("--summary-potential-weight", type=float, default=0.0)
    parser.add_argument(
        "--summary-potential-all-histories",
        action="store_true",
        help="Apply potential auxiliary loss to all histories instead of only 0-499 prior-point rows.",
    )
    parser.add_argument("--summary-potential-ranking-weight", type=float, default=0.0)
    parser.add_argument(
        "--summary-potential-ranking-all-histories",
        action="store_true",
        help="Apply potential ranking loss to all histories instead of only 0-499 prior-point rows.",
    )
    parser.add_argument(
        "--target-slice-weight",
        type=float,
        default=1.0,
        help="Upweight reliable target slices during training; 1.0 disables it.",
    )
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument(
        "--baseline-results",
        type=Path,
        default=Path("data/research/corrected_path/baseline_results.json"),
    )
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/research/corrected_path/text_history_cross_encoder.pt"),
    )
    parser.add_argument("--min-slice-rows", type=int, default=100)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    start_year = None if args.start_year <= 0 else args.start_year
    max_examples = None if args.max_examples <= 0 else args.max_examples
    if args.predict_only:
        results = build_text_history_prediction_artifacts(
            args.event_data,
            args.matches,
            args.match_features,
            args.checkpoint,
            args.output_dir,
            args.max_history_tokens,
            args.min_history_tokens,
            start_year,
            args.validation_year,
            args.test_year,
            args.batch_size,
            args.min_slice_rows,
        )
    else:
        results = train_text_history_cross_encoder(
            args.event_data,
            args.matches,
            args.match_features,
            args.vocab,
            args.output_dir,
            args.max_history_tokens,
            args.min_history_tokens,
            start_year,
            args.validation_year,
            args.test_year,
            args.epochs,
            args.batch_size,
            args.learning_rate,
            max_examples,
            args.baseline_results,
            args.contrastive_weight,
            args.contrastive_temperature,
            args.contrastive_grouped_batches,
            args.contrastive_pairs_per_player,
            args.view_pretrain_epochs,
            args.view_pretrain_min_tokens,
            args.view_pretrain_max_tokens,
            args.view_pretrain_temperature,
            args.view_pretrain_hard_negatives,
            args.view_pretrain_early_history_weight,
            args.summary_contrastive_weight,
            args.summary_contrastive_temperature,
            args.summary_pretrain_epochs,
            args.summary_pretrain_freeze_encoder,
            args.summary_pretrain_freeze_summary_path,
            args.summary_trajectory_weight,
            args.summary_trajectory_window_matches,
            args.summary_future_profile_ranking_weight,
            args.summary_future_profile_ranking_temperature,
            args.summary_future_text_ranking_weight,
            args.summary_future_text_ranking_temperature,
            args.summary_future_text_max_tokens,
            args.summary_future_text_pretrain_epochs,
            args.summary_potential_weight,
            not args.summary_potential_all_histories,
            args.summary_potential_ranking_weight,
            not args.summary_potential_ranking_all_histories,
            args.target_slice_weight,
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
