"""Tests for PyTorch Lightning trainer"""
import pytest
import torch
import torch.nn.functional as F
from src.model import TennisMatchModel
from src.trainer import TennisMatchTrainer


@pytest.fixture
def trainer_module():
    """Create trainer with small model"""
    player_hand_map = {i: i % 2 for i in range(50)}
    player_height_map = {i: 180.0 + i for i in range(50)}
    
    model = TennisMatchModel(
        num_players=50,
        player_hand_map=player_hand_map,
        player_height_map=player_height_map,
        player_emb_dim=16,
        height_bins=10,
        context_dim=6,
        token_dim=32
    )
    
    return TennisMatchTrainer(model, lr=1e-3)


def test_trainer_initialization(trainer_module):
    """Test trainer initializes correctly"""
    assert trainer_module.lr == 1e-3
    assert hasattr(trainer_module, 'bce_loss')
    assert hasattr(trainer_module, 'ce_loss')  # For categorical complexity
    assert hasattr(trainer_module, 'train_accuracy')


def test_training_step(trainer_module):
    """Test single training step"""
    batch = {
        'player_a': torch.tensor([0, 1, 2]),
        'player_b': torch.tensor([3, 4, 5]),
        'winner': torch.tensor([1.0, 0.0, 1.0]),
        'surface': torch.tensor([0, 1, 2]),
        'court': torch.tensor([0, 1, 0]),
        'complexity': torch.tensor([0, 1, 2])  # Class indices
    }
    
    loss = trainer_module.training_step(batch, 0)
    
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0  # Scalar
    assert not torch.isnan(loss)


def test_validation_step(trainer_module):
    """Test validation step"""
    batch = {
        'player_a': torch.tensor([0, 1]),
        'player_b': torch.tensor([2, 3]),
        'winner': torch.tensor([1.0, 0.0]),
        'surface': torch.tensor([0, 1]),
        'court': torch.tensor([0, 0]),
        'complexity': torch.tensor([1, 2])
    }
    
    trainer_module.validation_step(batch, 0)
    # Should not raise error


def test_predict_match(trainer_module):
    """Test match prediction with uncertainty"""
    trainer_module.eval()
    
    result = trainer_module.predict_match(
        player_a_idx=0,
        player_b_idx=1,
        surface=0,  # Hard
        court=0,     # Outdoor
        n_samples=10  # Fewer samples for speed
    )
    
    assert 'player_a_win_prob' in result
    assert 'player_b_win_prob' in result
    assert 'expected_total_games' in result
    assert 'complexity_class' in result
    assert 'complexity_description' in result
    assert 'epistemic_uncertainty' in result
    assert 'aleatoric_uncertainty' in result
    assert 'confidence' in result
    
    # Probabilities should sum to 1
    assert abs(result['player_a_win_prob'] + result['player_b_win_prob'] - 1.0) < 1e-5
    
    # Complexity class should be 0-3
    assert 0 <= result['complexity_class'] <= 3


def test_predict_all_surfaces(trainer_module):
    """Test predictions work on all surface types"""
    trainer_module.eval()
    
    for surface_idx in range(4):  # 0=Hard, 1=Clay, 2=Grass, 3=Carpet
        result = trainer_module.predict_match(0, 1, surface_idx, 0, n_samples=5)
        assert result is not None
        assert 'player_a_win_prob' in result


def test_optimizer_configuration(trainer_module):
    """Test optimizer and scheduler setup"""
    optim_config = trainer_module.configure_optimizers()
    
    assert 'optimizer' in optim_config
    assert 'lr_scheduler' in optim_config
    assert optim_config['lr_scheduler']['monitor'] == 'val/total_loss'
