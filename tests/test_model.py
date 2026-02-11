"""Tests for neural network model"""
import pytest
import torch
import torch.nn.functional as F
from src.model import TennisMatchModel


@pytest.fixture
def model():
    """Create test model"""
    player_hand_map = {i: i % 2 for i in range(100)}
    player_height_map = {i: 180.0 + i * 0.5 for i in range(100)}
    
    return TennisMatchModel(
        num_players=100,
        player_hand_map=player_hand_map,
        player_height_map=player_height_map,
        player_emb_dim=32,
        height_bins=14,
        context_dim=6,  # 4 surfaces + 2 court types
        token_dim=64
    )


def test_model_initialization(model):
    """Test model initializes correctly"""
    assert model.num_players == 100
    assert model.emb_dim == 32
    assert model.height_bins_count == 14
    assert model.static_dim == 16  # 2 hand + 14 height


def test_forward_pass(model):
    """Test forward pass with all 4 surfaces"""
    batch_size = 4
    
    pa = torch.randint(0, 100, (batch_size,))
    pb = torch.randint(0, 100, (batch_size,))
    
    # Test all 4 surfaces
    for surface_idx in range(4):
        surf = F.one_hot(torch.tensor([surface_idx] * batch_size), num_classes=4).float()
        court = F.one_hot(torch.zeros(batch_size, dtype=torch.long), num_classes=2).float()
        
        outputs = model(pa, pb, surf, court)
        
        assert 'winner_logit' in outputs
        assert 'complexity_logits' in outputs
        assert outputs['winner_logit'].shape == (batch_size,)
        assert outputs['complexity_logits'].shape == (batch_size, 4)  # 4 complexity classes


def test_add_new_player(model):
    """Test adding a new player to model"""
    initial_players = model.num_players
    
    new_idx = model.add_new_player(player_id=999, hand='L', height=190.0)
    
    assert model.num_players == initial_players + 1
    assert new_idx == initial_players
    assert model.player_hand_map[999] == 1  # L=1
    assert model.player_height_map[999] == 190.0


def test_piecewise_linear_encoding(model):
    """Test height encoding"""
    heights = torch.tensor([160.0, 185.0, 210.0])
    encoded = model.piecewise_linear_encode(heights)
    
    assert encoded.shape == (3, model.height_bins_count)
    assert (encoded >= 0).all() and (encoded <= 1).all()


def test_model_outputs_valid_range(model):
    """Test model outputs are in valid ranges"""
    pa = torch.tensor([0, 1, 2])
    pb = torch.tensor([3, 4, 5])
    surf = F.one_hot(torch.tensor([0, 1, 2]), num_classes=4).float()
    court = F.one_hot(torch.zeros(3, dtype=torch.long), num_classes=2).float()
    
    with torch.no_grad():
        outputs = model(pa, pb, surf, court)
        
        # Winner logits can be any value (sigmoid later)
        assert outputs['winner_logit'].shape == (3,)
        
        # Complexity logits should produce valid probabilities after softmax
        probs = torch.softmax(outputs['complexity_logits'], dim=-1)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)
