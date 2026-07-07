---
type: module
tags:
  - src
  - data
---

# Data Loader

Source: `src/data_loader.py`

## Responsibilities

- Load player metadata from `atp_players.csv`
- Load yearly singles match files, plus doubles optionally
- Filter unusable rows and low-volume players
- Encode surface and inferred court type
- Derive match complexity from score strings
- Build player id/index mappings plus hand and height feature maps
- Prepare the final doubled training frame

## Important Outputs

- `players_df`
- `matches_df`
- `player_id_to_idx`
- `idx_to_player_id`
- `player_hand_map`
- `player_height_map`
- training dataframe with `player_a_idx`, `player_b_idx`, `winner_is_a`, and `complexity_norm`

## Key Assumptions

- Surface encoding supports `Hard`, `Clay`, `Grass`, and `Carpet`.
- Court type is inferred heuristically from tournament names and Carpet matches.
- Complexity bins are:
  - `0`: 0-18 games
  - `1`: 19-24 games
  - `2`: 25-30 games
  - `3`: 31+ games

## Main Connections

- Supplies training inputs to [[dataset-layer]]
- Supplies feature maps used by [[model-architecture]]
- Writes mappings consumed by [[inference-layer]]

## Risks Or Fragility

- It depends on an external on-disk data tree that is not present in the tracked repo snapshot.
- Court-type inference is heuristic rather than sourced from raw data.
