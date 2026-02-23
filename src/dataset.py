import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from typing import Dict, Tuple


class TennisMatchDataset(Dataset):
    """PyTorch Dataset for tennis matches"""
    
    def __init__(self, dataframe: pd.DataFrame):
        """
        Args:
            dataframe: DataFrame with columns:
                - player_a_idx: Index of player A
                - player_b_idx: Index of player B
                - winner_is_a: 1 if player A won, 0 if player B won
                - surface_encoded: Surface type (0=Hard, 1=Clay, 2=Grass, 3=Carpet)
                - court_type: Court type (0=Outdoor, 1=Indoor)
                - complexity_norm: Complexity class (0=quick, 1=normal, 2=long, 3=very long)
                - age_a: Normalized age of player A
                - age_b: Normalized age of player B
        """
        self.data = dataframe.reset_index(drop=True)
        
        # Pre-extract arrays for faster access
        self.player_a = torch.tensor(self.data['player_a_idx'].values, dtype=torch.long)
        self.player_b = torch.tensor(self.data['player_b_idx'].values, dtype=torch.long)
        self.winner = torch.tensor(self.data['winner_is_a'].values, dtype=torch.float32)
        self.surface = torch.tensor(self.data['surface_encoded'].values, dtype=torch.long)
        self.court = torch.tensor(self.data['court_type'].values, dtype=torch.long)
        self.complexity = torch.tensor(self.data['complexity_norm'].values, dtype=torch.long)  # Class indices
        self.age_a = torch.tensor(self.data['age_a'].values, dtype=torch.float32)
        self.age_b = torch.tensor(self.data['age_b'].values, dtype=torch.float32)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            'player_a': self.player_a[idx],
            'player_b': self.player_b[idx],
            'winner': self.winner[idx],
            'surface': self.surface[idx],
            'court': self.court[idx],
            'complexity': self.complexity[idx],
            'age_a': self.age_a[idx],
            'age_b': self.age_b[idx]
        }


def create_dataloaders(train_df: pd.DataFrame, val_df: pd.DataFrame,
                       batch_size: int = 256, num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders"""
    
    train_dataset = TennisMatchDataset(train_df)
    val_dataset = TennisMatchDataset(val_df)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_val_split(df: pd.DataFrame, val_ratio: float = 0.15, 
                    time_based: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into train and validation sets
    
    Args:
        df: Full dataset DataFrame
        val_ratio: Fraction of data for validation
        time_based: If True, use later matches for validation (more realistic)
                   If False, random split
    """
    if time_based and 'tourney_date' in df.columns:
        # Sort by date and use latest matches for validation
        df = df.sort_values('tourney_date').reset_index(drop=True)
        split_idx = int(len(df) * (1 - val_ratio))
        train_df = df.iloc[:split_idx]
        val_df = df.iloc[split_idx:]
    else:
        # Random split
        val_size = int(len(df) * val_ratio)
        val_df = df.sample(n=val_size, random_state=42)
        train_df = df.drop(val_df.index)
    
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")
    return train_df, val_df
