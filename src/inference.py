#!/usr/bin/env python3
"""
Inference utilities for Tennis Match Prediction Model
"""
import torch
import pickle
from typing import Dict, List, Tuple
import pandas as pd

from src.trainer import TennisMatchTrainer


class TennisPredictor:
    """Wrapper for making predictions with a trained model"""
    
    def __init__(self, checkpoint_path: str, mappings_path: str, device: str = 'cpu'):
        """
        Args:
            checkpoint_path: Path to PyTorch Lightning checkpoint
            mappings_path: Path to player mappings pickle file
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.device = device
        
        # Load player mappings
        print(f"Loading player mappings from {mappings_path}...")
        with open(mappings_path, 'rb') as f:
            mappings = pickle.load(f)
        
        self.player_id_to_idx = mappings['player_id_to_idx']
        self.idx_to_player_id = mappings['idx_to_player_id']
        self.player_hand_map = mappings['player_hand_map']
        self.player_height_map = mappings['player_height_map']
        
        # Load model
        print(f"Loading model from {checkpoint_path}...")
        
        # Create a dummy model with the right architecture
        from src.model import TennisMatchModel
        num_players = len(self.player_id_to_idx)
        
        # We need to load the checkpoint to get hyperparameters
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # Create model with saved architecture
        model = TennisMatchModel(
            num_players=num_players,
            player_hand_map=self.player_hand_map,
            player_height_map=self.player_height_map,
            player_emb_dim=64,  # Default from training
            height_bins=14,     # Default from training
            token_dim=128       # Default from training
        )
        
        # Load trainer with the model
        self.trainer_module = TennisMatchTrainer.load_from_checkpoint(
            checkpoint_path,
            model=model,
            map_location=device
        )
        self.trainer_module.eval()
        self.trainer_module.to(device)
        
        print(f"Model loaded successfully! Total players: {len(self.player_id_to_idx)}")
    
    def predict(self, player_a_id: int, player_b_id: int, 
                surface: str = 'Hard', court: str = 'Outdoor') -> Dict:
        """Predict match outcome between two players
        
        Args:
            player_a_id: Player A's ID
            player_b_id: Player B's ID
            surface: Court surface ('Hard', 'Clay', or 'Grass')
            court: Court type ('Outdoor' or 'Indoor')
        
        Returns:
            Dictionary with prediction results
        """
        # Convert player IDs to indices
        if player_a_id not in self.player_id_to_idx:
            raise ValueError(f"Player A (ID {player_a_id}) not found in dataset")
        if player_b_id not in self.player_id_to_idx:
            raise ValueError(f"Player B (ID {player_b_id}) not found in dataset")
        
        player_a_idx = self.player_id_to_idx[player_a_id]
        player_b_idx = self.player_id_to_idx[player_b_id]
        
        # Encode surface and court
        surface_map = {'Hard': 0, 'Clay': 1, 'Grass': 2}
        court_map = {'Outdoor': 0, 'Indoor': 1}
        
        surface_encoded = surface_map.get(surface, 0)
        court_encoded = court_map.get(court, 0)
        
        # Make prediction
        result = self.trainer_module.predict_match(
            player_a_idx, player_b_idx,
            surface_encoded, court_encoded
        )
        
        # Add metadata
        result['player_a_id'] = player_a_id
        result['player_b_id'] = player_b_id
        result['surface'] = surface
        result['court'] = court
        
        return result
    
    def predict_batch(self, matches: List[Dict]) -> List[Dict]:
        """Predict multiple matches
        
        Args:
            matches: List of dicts with keys 'player_a_id', 'player_b_id', 
                    'surface', 'court'
        
        Returns:
            List of prediction dictionaries
        """
        results = []
        for match in matches:
            result = self.predict(
                match['player_a_id'],
                match['player_b_id'],
                match.get('surface', 'Hard'),
                match.get('court', 'Outdoor')
            )
            results.append(result)
        return results
    
    def get_player_strength(self, player_id: int) -> torch.Tensor:
        """Get learned skill embedding for a player
        
        Args:
            player_id: Player's ID
        
        Returns:
            Player's skill embedding tensor
        """
        if player_id not in self.player_id_to_idx:
            raise ValueError(f"Player ID {player_id} not found")
        
        player_idx = self.player_id_to_idx[player_id]
        idx_tensor = torch.tensor([player_idx], dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            embedding = self.trainer_module.model.get_player_embedding(idx_tensor)
        
        return embedding.cpu()
    
    def compare_players(self, player_ids: List[int], surface: str = 'Hard',
                       court: str = 'Outdoor') -> pd.DataFrame:
        """Create a head-to-head comparison matrix
        
        Args:
            player_ids: List of player IDs to compare
            surface: Court surface
            court: Court type
        
        Returns:
            DataFrame with win probabilities (row vs column)
        """
        matrix = []
        
        for i, pid_a in enumerate(player_ids):
            row = []
            for j, pid_b in enumerate(player_ids):
                if i == j:
                    row.append(0.5)  # Same player
                else:
                    result = self.predict(pid_a, pid_b, surface, court)
                    row.append(result['player_a_win_prob'])
            matrix.append(row)
        
        df = pd.DataFrame(matrix, index=player_ids, columns=player_ids)
        return df
    
    def rank_players(self, player_ids: List[int], surface: str = 'Hard') -> List[Tuple[int, float]]:
        """Rank players by expected win rate against each other
        
        Args:
            player_ids: List of player IDs to rank
            surface: Court surface
        
        Returns:
            List of (player_id, avg_win_prob) tuples, sorted by strength
        """
        scores = []
        
        for pid in player_ids:
            total_win_prob = 0
            matches = 0
            
            for opponent_pid in player_ids:
                if pid != opponent_pid:
                    result = self.predict(pid, opponent_pid, surface, 'Outdoor')
                    total_win_prob += result['player_a_win_prob']
                    matches += 1
            
            avg_win_prob = total_win_prob / matches if matches > 0 else 0.5
            scores.append((pid, avg_win_prob))
        
        # Sort by win probability
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores
    
    def get_player_info(self, player_id: int) -> Dict:
        """Get information about a player
        
        Args:
            player_id: Player's ID
        
        Returns:
            Dictionary with player information
        """
        if player_id not in self.player_id_to_idx:
            return {'error': 'Player not found'}
        
        hand_idx = self.player_hand_map.get(player_id, 0)
        hand = 'Right' if hand_idx == 0 else 'Left'
        height = self.player_height_map.get(player_id, 185.0)
        
        return {
            'player_id': player_id,
            'index': self.player_id_to_idx[player_id],
            'hand': hand,
            'height_cm': height
        }


def load_predictor(checkpoint_path: str = 'checkpoints/last.ckpt',
                   mappings_path: str = 'data/player_mappings.pkl',
                   device: str = 'cpu') -> TennisPredictor:
    """Convenience function to load a predictor
    
    Args:
        checkpoint_path: Path to checkpoint
        mappings_path: Path to player mappings
        device: Device to use
    
    Returns:
        TennisPredictor instance
    """
    return TennisPredictor(checkpoint_path, mappings_path, device)


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Tennis Match Prediction - Inference")
    parser.add_argument('--checkpoint', type=str, default='checkpoints/last.ckpt',
                        help='Path to model checkpoint')
    parser.add_argument('--mappings', type=str, default='data/player_mappings.pkl',
                        help='Path to player mappings')
    parser.add_argument('--player_a', type=int, required=True,
                        help='Player A ID')
    parser.add_argument('--player_b', type=int, required=True,
                        help='Player B ID')
    parser.add_argument('--surface', type=str, default='Hard',
                        choices=['Hard', 'Clay', 'Grass'],
                        help='Court surface')
    parser.add_argument('--court', type=str, default='Outdoor',
                        choices=['Outdoor', 'Indoor'],
                        help='Court type')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use')
    
    args = parser.parse_args()
    
    # Load predictor
    predictor = load_predictor(args.checkpoint, args.mappings, args.device)
    
    # Make prediction
    print("\n" + "=" * 80)
    print("Match Prediction")
    print("=" * 80)
    
    result = predictor.predict(
        args.player_a, args.player_b,
        args.surface, args.court
    )
    
    print(f"\nPlayer A (ID {args.player_a}) win probability: {result['player_a_win_prob']:.2%}")
    print(f"Player B (ID {args.player_b}) win probability: {result['player_b_win_prob']:.2%}")
    print(f"Expected total games: {result['expected_total_games']:.1f}")
    print(f"Match uncertainty: {result['uncertainty']:.2%}")
    print(f"Surface: {args.surface}")
    print(f"Court: {args.court}")
    print("\n" + "=" * 80)
