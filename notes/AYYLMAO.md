---
type: overview
tags:
  - repo
  - architecture
---

# The YOLO goal

Fine-tune a light-weight LLM to predict tennis game results. Consider using Mistral.

## YOLO subgoals

### Construct a dataset including

- yearly ELO rankings for all available players
- Player's information (hand, start playing, birth year, country of origin, everything you can find in the respective player cards)
- Charted games, including point-by-point text description aligned with scores as well as tabular statistics.

### Model interface

The inference appraoch should be as follows:
The user inputs competing player names and the model outputs a probability of A winning over the B and match complexity expectations (total number of points, length of the game).

Each player should have corresponding learnt embeddings cross attended to the enemy player embeddings and court surface, location embeddings. The model should automatically define player's ages based on the currrent date and the player database.

New players should be initatilied with the average embedding of the learnt players given the date of birth, hand and country of origin features.

### Benchmarks

After the prototype is built, it should be benchmarked against a simple GBM predictor built on ELO and stable features (date of birth, hand and country of origin features) of the players. We aim to beat that benchmark.

### Comments

Building a reliable dataset is the most important part. Concentrate on this before starting building model prototypes.

The location of data to build the dataset from is located at notes/example.md

Try to use efficient formats for dataset storage like parquet but also include lightweight CLI to access these data easily.

### Ideas

Can we use learnt player embedddings to infer a "potential" metrics per player, i.e. the likelihood of a player becoming a star player.

One way to think of it, is via proximity of a player to one of the known stars in the embedding space. This holds, assumming that there are none new "star" type embeddings, which is likely not to hold.

Another way to think about is as a likelihood, that is updated every new game of the player. However, to test this we would need to train submodels on the star-player excluded dataset.

Are we predicting better than the odd's ratio?
Instead of evaulating simply on accuracy and ROC-AUC, add evaluation against the standard sport's broker odd's ratio. What performs better on it, GBM or the Qwen-assisted point embeddings.
