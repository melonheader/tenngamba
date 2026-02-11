"""Integration tests for complete pipeline"""
import pytest
import torch
from pathlib import Path
from src.data_loader import TennisDataLoader
from src.dataset import create_dataloaders, train_val_split
from src.model import TennisMatchModel
from src.trainer import TennisMatchTrainer


@pytest.fixture(scope="module")
def full_pipeline():
    """Set up complete pipeline with real data"""
    # Load data
    loader = TennisDataLoader()
    loader.load_players()
    loader.load_matches(2023, 2023)
    loader.preprocess_matches(min_matches_per_player=20)
    loader.build_player_mappings()
    
    # Prepare datasets
    full_df = loader.prepare_training_data()
    train_df, val_df = train_val_split(full_df, val_ratio=0.2)
    
    # Create model
    model = TennisMatchModel(
        num_players=loader.get_num_players(),
        player_hand_map=loader.player_hand_map,
        player_height_map=loader.player_height_map,
        player_emb_dim=32,
        height_bins=10,
        context_dim=6,
        token_dim=64
    )
    
    trainer = TennisMatchTrainer(model, lr=1e-3)
    
    return {
        'loader': loader,
        'train_df': train_df,
        'val_df': val_df,
        'model': model,
        'trainer': trainer
    }


def test_end_to_end_data_flow(full_pipeline):
    """Test complete data flow from loading to model input"""
    train_loader, val_loader = create_dataloaders(
        full_pipeline['train_df'],
        full_pipeline['val_df'],
        batch_size=32,
        num_workers=0
    )
    
    # Get a batch
    batch = next(iter(train_loader))
    
    # Should have all required keys
    assert all(k in batch for k in ['player_a', 'player_b', 'winner', 'surface', 'court', 'complexity'])
    
    # Should be correct types
    assert batch['player_a'].dtype == torch.long
    assert batch['winner'].dtype == torch.float32
    assert batch['complexity'].dtype == torch.long  # Categorical


def test_batch_through_model(full_pipeline):
    """Test batch can pass through model"""
    train_loader, _ = create_dataloaders(
        full_pipeline['train_df'],
        full_pipeline['val_df'],
        batch_size=16,
        num_workers=0
    )
    
    batch = next(iter(train_loader))
    trainer = full_pipeline['trainer']
    
    # Should not raise error
    loss = trainer.training_step(batch, 0)
    assert not torch.isnan(loss)


def test_prediction_with_real_players(full_pipeline):
    """Test prediction with actual player data"""
    loader = full_pipeline['loader']
    trainer = full_pipeline['trainer']
    trainer.eval()
    
    # Get first two players
    player_indices = list(range(min(2, loader.get_num_players())))
    
    if len(player_indices) >= 2:
        result = trainer.predict_match(
            player_a_idx=player_indices[0],
            player_b_idx=player_indices[1],
            surface=0,
            court=0,
            n_samples=10
        )
        
        assert 0 <= result['player_a_win_prob'] <= 1
        assert 0 <= result['confidence'] <= 1


def test_all_surfaces_with_real_data(full_pipeline):
    """Test all 4 surface types work with real data"""
    trainer = full_pipeline['trainer']
    trainer.eval()
    
    surface_names = ['Hard', 'Clay', 'Grass', 'Carpet']
    
    for surface_idx, name in enumerate(surface_names):
        result = trainer.predict_match(0, 1, surface_idx, 0, n_samples=5)
        assert result is not None, f"Failed for surface: {name}"


def test_data_statistics_are_valid(full_pipeline):
    """Test that processed data has expected properties"""
    loader = full_pipeline['loader']
    
    # Should have reasonable number of matches
    assert len(loader.matches_df) > 1000
    
    # Should have multiple surfaces
    surfaces = loader.matches_df['surface'].unique()
    assert len(surfaces) >= 2  # At least Hard and Clay
    
    # Complexity should be quantized
    train_df = full_pipeline['train_df']
    assert train_df['complexity_norm'].isin([0, 1, 2, 3]).all()
