"""Tests for dataset and data loaders"""
import pytest
import pandas as pd
import torch
from src.dataset import TennisMatchDataset, create_dataloaders, train_val_split


@pytest.fixture
def sample_dataframe():
    """Create sample DataFrame for testing"""
    return pd.DataFrame({
        'player_a_idx': [0, 1, 2, 3, 4],
        'player_b_idx': [1, 2, 3, 4, 0],
        'winner_is_a': [1, 0, 1, 0, 1],
        'surface_encoded': [0, 1, 2, 3, 0],
        'court_type': [0, 1, 0, 1, 0],
        'complexity_norm': [0, 1, 2, 3, 1],
        'tourney_date': ['20230101', '20230115', '20230201', '20230215', '20230301']
    })


def test_dataset_creation(sample_dataframe):
    """Test dataset initialization"""
    dataset = TennisMatchDataset(sample_dataframe)
    
    assert len(dataset) == 5
    assert dataset.player_a.dtype == torch.long
    assert dataset.winner.dtype == torch.float32
    assert dataset.complexity.dtype == torch.long  # Categorical now


def test_dataset_getitem(sample_dataframe):
    """Test dataset item retrieval"""
    dataset = TennisMatchDataset(sample_dataframe)
    sample = dataset[0]
    
    assert isinstance(sample, dict)
    assert 'player_a' in sample
    assert 'player_b' in sample
    assert 'winner' in sample
    assert 'surface' in sample
    assert 'court' in sample
    assert 'complexity' in sample


def test_train_val_split_time_based(sample_dataframe):
    """Test time-based train/val split"""
    train_df, val_df = train_val_split(sample_dataframe, val_ratio=0.2, time_based=True)
    
    assert len(train_df) + len(val_df) == len(sample_dataframe)
    assert len(val_df) == 1  # 20% of 5
    
    # Validation should have later dates
    if len(val_df) > 0 and 'tourney_date' in val_df.columns:
        assert val_df['tourney_date'].min() >= train_df['tourney_date'].max()


def test_train_val_split_random(sample_dataframe):
    """Test random train/val split"""
    df_no_date = sample_dataframe.drop(columns=['tourney_date'])
    train_df, val_df = train_val_split(df_no_date, val_ratio=0.2, time_based=False)
    
    assert len(train_df) + len(val_df) == len(df_no_date)


def test_create_dataloaders(sample_dataframe):
    """Test dataloader creation"""
    train_df = sample_dataframe.iloc[:3]
    val_df = sample_dataframe.iloc[3:]
    
    train_loader, val_loader = create_dataloaders(
        train_df, val_df, batch_size=2, num_workers=0
    )
    
    assert len(train_loader) > 0
    assert len(val_loader) > 0
    
    # Test batch retrieval
    batch = next(iter(train_loader))
    assert 'player_a' in batch
    assert batch['player_a'].shape[0] <= 2  # Batch size
