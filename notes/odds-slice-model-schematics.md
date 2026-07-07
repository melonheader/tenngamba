---
type: support
tags:
  - modelling
  - evaluation
  - odds
  - schematics
---

# Odds-Slice Model Schematics

These are the models from the rare odds-breaking comparison. The current
analysis used Elo-implied favorite odds as a proxy because no bookmaker odds
feed exists in `data/`.

## Elo Favorite

```mermaid
flowchart LR
    A["Player A pre-match Elo"] --> D["Elo difference"]
    B["Player B pre-match Elo"] --> D
    D --> P["Elo-implied P(A wins)"]
    P --> F{"P(A) >= 0.5?"}
    F -->|"yes"| PA["Pick player A"]
    F -->|"no"| PB["Pick player B"]
```

## Structured GBM

```mermaid
flowchart LR
    S["Stable pre-match features"] --> X["Feature matrix"]
    C["Surface / tour / round"] --> X
    H["Chronological history stats"] --> X
    X --> G["HistGradientBoostingClassifier"]
    G --> P["P(player A wins)"]
```

## Event Embeddings

```mermaid
flowchart LR
    S["Structured features"] --> X["Feature matrix"]
    P["Point aggregate features"] --> X
    E["Prior point-event encoder embeddings"] --> X
    X --> G["HistGradientBoostingClassifier"]
    G --> W["P(player A wins)"]
```

## Qwen Hard Label

```mermaid
flowchart LR
    M["Match summary prompt"] --> Q["Qwen LoRA adapter"]
    Q --> J["Generated JSON prediction"]
    J --> L["Predicted winner label"]
    L --> P["0 or 1 as P(player A wins)"]
```

## Text-History Cross-Encoder

```mermaid
flowchart LR
    A["Player A prior decoded point history"] --> EA["Text-history encoder"]
    B["Player B prior decoded point history"] --> EB["Text-history encoder"]
    C["Surface and match context"] --> EC["Context embeddings"]
    EA --> X["Cross-attention matchup encoder"]
    EB --> X
    EC --> X
    X --> W["P(player A wins)"]
    X --> T["Expected total points"]
```

## Fusion

```mermaid
flowchart LR
    S["Structured probability"] --> F["Validation-fitted logistic calibrator"]
    P["Structured + points probability"] --> F
    E["Event-embedding probability"] --> F
    Q["Qwen hard-label signal"] --> F
    T["Text-history probability"] --> F
    F --> W["Fused P(player A wins)"]
```
