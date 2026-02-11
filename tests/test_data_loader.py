"""Tests for data loading and preprocessing"""
import pytest
import pandas as pd
from pathlib import Path
from src.data_loader import TennisDataLoader


@pytest.fixture
def data_loader():
    """Create data loader instance"""
    return TennisDataLoader()


def test_load_players(data_loader):
    """Test player data loading"""
    players = data_loader.load_players()
    
    assert isinstance(players, pd.DataFrame)
    assert len(players) > 0
    assert 'hand' in players.columns
    assert 'height' in players.columns


def test_load_matches_all_types(data_loader):
    """Test loading all singles match types"""
    data_loader.load_players()
    matches = data_loader.load_matches(2023, 2023, include_doubles=False)
    
    assert isinstance(matches, pd.DataFrame)
    assert len(matches) > 20000  # Should have Futures + Qual/Chall
    

def test_load_matches_excludes_doubles(data_loader):
    """Test that doubles are excluded by default"""
    data_loader.load_players()
    singles = data_loader.load_matches(2020, 2020, include_doubles=False)
    all_matches = data_loader.load_matches(2020, 2020, include_doubles=True)
    
    # Should have more matches when doubles included (if doubles files exist)
    assert len(all_matches) >= len(singles)


def test_preprocessing(data_loader):
    """Test match preprocessing"""
    data_loader.load_players()
    data_loader.load_matches(2023, 2024)
    processed = data_loader.preprocess_matches(min_matches_per_player=10)
    
    assert isinstance(processed, pd.DataFrame)
    assert 'surface_encoded' in processed.columns
    assert 'court_type' in processed.columns
    assert 'complexity' in processed.columns
    assert processed['surface_encoded'].isin([0, 1, 2, 3]).all()  # 4 surfaces
    assert processed['court_type'].isin([0, 1]).all()


def test_player_mappings(data_loader):
    """Test player mapping creation"""
    data_loader.load_players()
    data_loader.load_matches(2023, 2024)
    data_loader.preprocess_matches(min_matches_per_player=10)
    data_loader.build_player_mappings()
    
    num_players = data_loader.get_num_players()
    
    assert num_players > 0
    assert len(data_loader.player_id_to_idx) == num_players
    assert len(data_loader.idx_to_player_id) == num_players
    assert len(data_loader.player_hand_map) == num_players
    assert len(data_loader.player_height_map) == num_players


def test_complexity_quantization(data_loader):
    """Test complexity is quantized into 4 classes"""
    data_loader.load_players()
    data_loader.load_matches(2023, 2024)
    data_loader.preprocess_matches(min_matches_per_player=10)
    data_loader.build_player_mappings()
    
    train_df = data_loader.prepare_training_data()
    
    assert 'complexity_norm' in train_df.columns
    assert train_df['complexity_norm'].isin([0, 1, 2, 3]).all()
    

def test_surface_mapping_includes_carpet(data_loader):
    """Test that Carpet surface is properly mapped"""
    data_loader.load_players()
    data_loader.load_matches(1995, 1999)  # Era with Carpet courts
    data_loader.preprocess_matches(min_matches_per_player=5)
    
    # Should have Carpet matches
    carpet_matches = data_loader.matches_df[data_loader.matches_df['surface'] == 'Carpet']
    assert len(carpet_matches) > 0
    assert (carpet_matches['surface_encoded'] == 3).all()
