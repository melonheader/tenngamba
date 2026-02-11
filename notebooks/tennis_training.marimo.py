"""
Tennis Match Prediction - Interactive Notebook
Clean state management using marimo's reactive paradigm
"""

import marimo

__generated_with = "0.19.9"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # 🎾 Tennis Match Prediction System

    **Interactive ML Pipeline for ATP Match Predictions**

    This notebook provides a complete pipeline for:
    1. 📊 Loading and preprocessing ATP match data
    2. 🏋️ Training transformer-based prediction models
    3. 🎯 Running inference on custom matchups
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path

    # Setup paths
    notebook_dir = Path.cwd()
    project_root = notebook_dir.parent if notebook_dir.name == "notebooks" else notebook_dir
    sys.path.insert(0, str(project_root))

    # Imports
    import torch
    import pytorch_lightning as pl
    import pandas as pd
    import numpy as np
    from datetime import datetime

    from src.data_loader import TennisDataLoader
    from src.dataset import train_val_split, create_dataloaders
    from src.model import TennisMatchModel
    from src.trainer import TennisMatchTrainer


    return (
        TennisDataLoader,
        TennisMatchModel,
        TennisMatchTrainer,
        create_dataloaders,
        datetime,
        pl,
        project_root,
        train_val_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ---
    ## 1️⃣ Data Configuration
    """)
    return


@app.cell
def _(mo):
    """Data loading configuration"""
    start_year = mo.ui.slider(1968, 2024, value=2020, label="Start Year", show_value=True)
    end_year = mo.ui.slider(1968, 2024, value=2024, label="End Year", show_value=True)
    min_matches = mo.ui.slider(1, 50, value=10, label="Min Matches/Player", show_value=True)

    load_data_btn = mo.ui.run_button(label="📥 Load Data", kind="neutral")

    mo.vstack([
        mo.md("**Configure Data Range:**"),
        mo.hstack([start_year, end_year, min_matches], justify="start"),
        load_data_btn
    ])
    return end_year, load_data_btn, min_matches, start_year


@app.cell
def _(
    TennisDataLoader,
    end_year,
    load_data_btn,
    min_matches,
    mo,
    project_root,
    start_year,
    train_val_split,
):
    """Load and preprocess data"""
    mo.stop(not load_data_btn.value, mo.md("_Adjust sliders above and click **Load Data**_"))

    with mo.status.spinner(title=f"Loading data from {start_year.value} to {end_year.value}..."):
        # Initialize and load
        data_loader = TennisDataLoader(str(project_root / "data/jeffsackmann/tennis_atp"))
        data_loader.load_players()
        data_loader.load_matches(
            start_year=start_year.value, 
            end_year=end_year.value
        )
        data_loader.preprocess_matches(min_matches_per_player=min_matches.value)
        data_loader.build_player_mappings()

        # Prepare training data
        full_df = data_loader.prepare_training_data()
        train_df, val_df = train_val_split(full_df, val_ratio=0.15)

        # Statistics
        data_stats = {
            'total_matches': len(data_loader.matches_df),
            'total_players': data_loader.get_num_players(),
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'surfaces': data_loader.matches_df['surface'].value_counts().to_dict(),
            'complexity_dist': train_df['complexity_norm'].value_counts().sort_index().to_dict()
        }

    # Display stats
    complexity_labels = {0: "Quick (0-18)", 1: "Normal (19-24)", 2: "Long (25-30)", 3: "Very Long (31+)"}

    mo.md(f"""
    ### ✅ Data Loaded Successfully!

    **Dataset Statistics:**
    - Total Matches: **{data_stats['total_matches']:,}**
    - Unique Players: **{data_stats['total_players']:,}**
    - Training Samples: **{data_stats['train_samples']:,}**
    - Validation Samples: **{data_stats['val_samples']:,}**

    **Surface Distribution:** {', '.join([f"{k}: {v:,}" for k, v in data_stats['surfaces'].items()])}

    **Complexity Distribution:** {', '.join([f"{complexity_labels[k]}: {v:,}" for k, v in data_stats['complexity_dist'].items()])}
    """)
    return data_loader, full_df


@app.cell(hide_code=True)
def _(data_loader, mo):
    mo.stop(not data_loader)
    mo.md("---\n## 2️⃣ Model Configuration & Training")
    return


@app.cell
def _(data_loader, datetime, mo):
    """Model hyperparameters"""
    mo.stop(not data_loader)

    # Experiment configuration
    experiment_name = mo.ui.text(
        value=f"tennis_exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}", 
        label="Experiment Name"
    )

    # Architecture
    player_emb_dim = mo.ui.slider(16, 128, value=64, step=16, label="Player Embedding Dim", show_value=True)
    token_dim = mo.ui.slider(32, 256, value=128, step=32, label="Token Dimension", show_value=True)

    # Training
    epochs = mo.ui.slider(1, 50, value=10, label="Epochs", show_value=True)
    batch_size = mo.ui.slider(32, 512, value=256, step=32, label="Batch Size", show_value=True)
    learning_rate = mo.ui.number(0.0001, 0.01, value=0.001, step=0.0001, label="Learning Rate")
    patience = mo.ui.slider(1, 15, value=5, label="Early Stop Patience", show_value=True)

    # Data split
    val_ratio = mo.ui.slider(0.05, 0.30, value=0.15, step=0.05, label="Validation Ratio", show_value=True)

    train_model_btn = mo.ui.run_button(label="🏋️ Train Model", kind="danger")

    mo.vstack([
        mo.md("**Experiment Configuration:**"),
        experiment_name,
        mo.md("**Model Architecture:**"),
        mo.hstack([player_emb_dim, token_dim], justify="start"),
        mo.md("**Training Configuration:**"),
        mo.hstack([epochs, batch_size, learning_rate, patience], justify="start"),
        mo.md("**Data Split:**"),
        val_ratio,
        train_model_btn
    ])
    return (
        batch_size,
        epochs,
        experiment_name,
        learning_rate,
        patience,
        player_emb_dim,
        token_dim,
        train_model_btn,
        val_ratio,
    )


@app.cell
def _(
    TennisMatchModel,
    TennisMatchTrainer,
    batch_size,
    create_dataloaders,
    data_loader,
    datetime,
    epochs,
    experiment_name,
    full_df,
    learning_rate,
    mo,
    patience,
    pl,
    player_emb_dim,
    project_root,
    token_dim,
    train_model_btn,
    train_val_split,
    val_ratio,
):
    """Train the model"""
    mo.stop(not train_model_btn.value, mo.md("_Configure parameters and click **Train Model**_"))

    with mo.status.spinner(title=f"Training for {epochs.value} epochs..."):
        # Setup paths
        exp_name = experiment_name.value
        checkpoint_dir = project_root / "checkpoints" / exp_name
        log_dir = project_root / "logs" / exp_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        # Resplit with custom ratio
        _train_df, _val_df = train_val_split(full_df, val_ratio=val_ratio.value)

        # Create model
        model = TennisMatchModel(
            num_players=data_loader.get_num_players(),
            player_hand_map=data_loader.player_hand_map,
            player_height_map=data_loader.player_height_map,
            player_emb_dim=player_emb_dim.value,
            height_bins=14,
            context_dim=6,
            token_dim=token_dim.value
        )

        # Create trainer module
        trainer_module = TennisMatchTrainer(
            model=model,
            lr=learning_rate.value,
            weight_decay=1e-4
        )

        # Data loaders
        train_loader, val_loader = create_dataloaders(
            _train_df, _val_df, 
            batch_size=batch_size.value, 
            num_workers=0
        )

        # Setup PyTorch Lightning trainer with TensorBoard
        from pytorch_lightning.loggers import TensorBoardLogger

        tb_logger = TensorBoardLogger(
            save_dir=str(log_dir.parent),
            name=exp_name,
            version="",
            default_hp_metric=False
        )

        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename='epoch-{epoch:02d}-loss-{val/total_loss:.3f}',
            monitor='val/total_loss',
            mode='min',
            save_top_k=3,
            save_last=True
        )

        early_stop = pl.callbacks.EarlyStopping(
            monitor='val/total_loss',
            patience=patience.value,
            mode='min'
        )

        trainer = pl.Trainer(
            max_epochs=epochs.value,
            callbacks=[checkpoint_callback, early_stop],
            logger=tb_logger,
            enable_progress_bar=False,
            enable_model_summary=True,
            log_every_n_steps=10
        )

        # Train
        trainer.fit(trainer_module, train_loader, val_loader)

        # Results
        training_results = {
            'best_val_loss': checkpoint_callback.best_model_score.item(),
            'best_model_path': checkpoint_callback.best_model_path,
            'final_epoch': trainer.current_epoch,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'train_samples': len(_train_df),
            'val_samples': len(_val_df),
            'experiment_name': exp_name,
            'log_dir': str(log_dir)
        }

    mo.md(f"""
    ### ✅ Training Complete!

    **Experiment:** `{training_results['experiment_name']}`

    - **Best Validation Loss:** {training_results['best_val_loss']:.4f}
    - **Epochs Completed:** {training_results['final_epoch']}
    - **Training Samples:** {training_results['train_samples']:,}
    - **Validation Samples:** {training_results['val_samples']:,}
    - **Model saved:** `{training_results['best_model_path']}`
    - **TensorBoard logs:** `{training_results['log_dir']}`
    - **Timestamp:** {training_results['timestamp']}

    ---

    📊 **View Training Metrics:**
    ```bash
    tensorboard --logdir {training_results['log_dir']}
    ```
    """)
    return (trainer_module,)


@app.cell(hide_code=True)
def _(mo, trainer_module):
    mo.stop(not trainer_module)
    mo.md("---\n## 3️⃣ Match Prediction")
    return


@app.cell
def _(data_loader, mo, trainer_module):
    """Player and match configuration for inference"""
    mo.stop(not trainer_module)

    # Get all player names for autocomplete
    player_id_to_name = {
        pid: data_loader.get_player_name(pid) 
        for pid in data_loader.player_id_to_idx.keys()
    }
    player_names = [name for name in player_id_to_name.values() if name]

    # Player inputs with autocomplete
    player_a_input = mo.ui.text(
        placeholder="e.g., Novak Djokovic",
        label="Player A Name",
        full_width=False
    )
    player_b_input = mo.ui.text(
        placeholder="e.g., Rafael Nadal", 
        label="Player B Name",
        full_width=False
    )

    # Surface and court as text (cleaner than dropdowns)
    surface_input = mo.ui.dropdown(
        options=["Hard", "Clay", "Grass", "Carpet"],
        value="Hard",
        label="Surface"
    )
    court_input = mo.ui.dropdown(
        options=["Outdoor", "Indoor"],
        value="Outdoor",
        label="Court"
    )

    predict_btn = mo.ui.run_button(label="🎯 Predict Match", kind="success")

    mo.vstack([
        mo.md("**Enter Match Details:**"),
        mo.hstack([player_a_input, player_b_input], justify="start"),
        mo.hstack([surface_input, court_input], justify="start"),
        predict_btn
    ])
    return (
        court_input,
        player_a_input,
        player_b_input,
        player_id_to_name,
        predict_btn,
        surface_input,
    )


@app.cell
def _(
    court_input,
    data_loader,
    mo,
    player_a_input,
    player_b_input,
    player_id_to_name,
    predict_btn,
    surface_input,
    trainer_module,
):
    """Run prediction"""
    mo.stop(not predict_btn.value, mo.md("_Enter player names and click **Predict Match**_"))

    # Map player names to IDs and indices
    name_to_id = {v: k for k, v in player_id_to_name.items()}

    player_a_name = player_a_input.value.strip()
    player_b_name = player_b_input.value.strip()

    # Find best match for player names (case-insensitive)
    def find_player_id(name_input):
        name_lower = name_input.lower()
        for pid, pname in player_id_to_name.items():
            if pname and name_lower in pname.lower():
                return pid
        return None

    player_a_id = find_player_id(player_a_name)
    player_b_id = find_player_id(player_b_name)

    if not player_a_id or not player_b_id:
        mo.stop(True, mo.callout(
            mo.md(f"**Player not found!** Could not find: {player_a_name if not player_a_id else player_b_name}"),
            kind="warn"
        ))

    player_a_idx = data_loader.player_id_to_idx[player_a_id]
    player_b_idx = data_loader.player_id_to_idx[player_b_id]

    # Map surface and court
    surface_map = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}
    court_map = {"Outdoor": 0, "Indoor": 1}

    surface = surface_map[surface_input.value]
    court = court_map[court_input.value]

    # Get actual names
    actual_player_a = player_id_to_name[player_a_id]
    actual_player_b = player_id_to_name[player_b_id]

    # Run prediction
    prediction = trainer_module.predict_match(
        player_a_idx, player_b_idx, surface, court, n_samples=30
    )

    # Extract results
    win_prob_a = prediction['player_a_win_prob']
    win_prob_b = prediction['player_b_win_prob']
    complexity = prediction['complexity_description']
    expected_games = prediction['expected_total_games']
    confidence = prediction['confidence']
    uncertainty = prediction['total_uncertainty']

    # Determine favorite
    favorite = actual_player_a if win_prob_a > win_prob_b else actual_player_b
    favorite_prob = max(win_prob_a, win_prob_b)
    underdog = actual_player_b if win_prob_a > win_prob_b else actual_player_a
    underdog_prob = min(win_prob_a, win_prob_b)

    mo.md(f"""
    ### 🎾 Match Prediction Results

    **{actual_player_a}** vs **{actual_player_b}**  
    Surface: {surface_input.value} | Court: {court_input.value}

    ---

    #### 📊 Win Probabilities
    - **{actual_player_a}**: {win_prob_a*100:.1f}% {'🏆' if win_prob_a > win_prob_b else ''}
    - **{actual_player_b}**: {win_prob_b*100:.1f}% {'🏆' if win_prob_b > win_prob_a else ''}

    #### 🎲 Match Stats
    - **Favorite**: {favorite} ({favorite_prob*100:.1f}%)
    - **Underdog**: {underdog} ({underdog_prob*100:.1f}%)
    - **Expected Complexity**: {complexity}
    - **Expected Total Games**: {expected_games:.1f}

    #### 🎯 Confidence Metrics
    - **Model Confidence**: {confidence*100:.1f}%
    - **Total Uncertainty**: {uncertainty:.4f}
    - **Epistemic (Model) Uncertainty**: {prediction['epistemic_uncertainty']:.4f}
    - **Aleatoric (Data) Uncertainty**: {prediction['aleatoric_uncertainty']:.4f}

    {'⚠️ **Low confidence prediction!** Model is uncertain about this matchup.' if confidence < 0.6 else ''}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ---

    ## 💡 Usage Tips

    - **Data Loading**: More years = better generalization, but slower loading
    - **Training**: Watch validation loss - stop if it stops improving
    - **Inference**: Type partial player names (e.g., "Federer" finds "Roger Federer")
    - **Surfaces**: Carpet courts were common pre-2000, rare after 2009

    ## 📝 Technical Notes

    - Models use transformer architecture with MC Dropout for uncertainty
    - Complexity is binned into 4 categories based on total games
    - Player embeddings capture historical performance patterns
    - Checkpoints saved to `checkpoints/` directory
    """)
    return


if __name__ == "__main__":
    app.run()
