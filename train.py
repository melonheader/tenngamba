#!/usr/bin/env python3
"""
Training script for Tennis Match Prediction Model
"""
import argparse
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor

from src.data_loader import TennisDataLoader
from src.dataset import train_val_split, create_dataloaders
from src.model import TennisMatchModel
from src.trainer import TennisMatchTrainer


def main(args):
    # Set seed for reproducibility
    pl.seed_everything(42)
    
    print("=" * 80)
    print("Tennis Match Prediction Model - Training")
    print("=" * 80)
    
    # 1. Load and preprocess data
    print("\n[1/5] Loading data...")
    data_loader = TennisDataLoader(args.data_dir)
    data_loader.load_players()
    data_loader.load_matches(start_year=args.start_year, end_year=args.end_year)
    
    print("\n[2/5] Preprocessing matches...")
    data_loader.preprocess_matches(min_matches_per_player=args.min_matches)
    data_loader.build_player_mappings()
    
    # Save mappings for later use
    data_loader.save_mappings(args.mappings_path)
    
    # Prepare training data
    train_data = data_loader.prepare_training_data()
    
    # Split into train and validation
    train_df, val_df = train_val_split(
        train_data,
        val_ratio=args.val_ratio,
        time_based=args.time_based_split
    )
    
    # Create dataloaders
    print("\n[3/5] Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        train_df, val_df,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # 3. Create model
    print("\n[4/5] Initializing model...")
    num_players = data_loader.get_num_players()
    print(f"Total players: {num_players}")
    
    model = TennisMatchModel(
        num_players=num_players,
        player_hand_map=data_loader.player_hand_map,
        player_height_map=data_loader.player_height_map,
        player_emb_dim=args.emb_dim,
        height_bins=args.height_bins,
        token_dim=args.token_dim
    )
    
    # Wrap in trainer
    trainer_module = TennisMatchTrainer(
        model=model,
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 4. Setup PyTorch Lightning trainer
    print("\n[5/5] Setting up trainer...")
    
    callbacks = [
        ModelCheckpoint(
            dirpath=args.checkpoint_dir,
            filename='tennis-{epoch:02d}-{val/total_loss:.4f}',
            monitor='val/total_loss',
            mode='min',
            save_top_k=3,
            save_last=True
        ),
        EarlyStopping(
            monitor='val/total_loss',
            patience=args.patience,
            mode='min',
            verbose=True
        ),
        LearningRateMonitor(logging_interval='epoch')
    ]
    
    # Loggers - both CSV and TensorBoard
    loggers = [
        pl.loggers.CSVLogger(
            save_dir=args.log_dir,
            name='tennis_model'
        ),
        pl.loggers.TensorBoardLogger(
            save_dir=args.log_dir,
            name='tennis_model'
        )
    ]
    
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        callbacks=callbacks,
        logger=loggers,  # Multiple loggers
        accelerator='auto',
        devices=1,
        precision=args.precision,
        gradient_clip_val=1.0,
        log_every_n_steps=50,
        deterministic=True
    )
    
    # 5. Train
    print("\n" + "=" * 80)
    print("Starting training...")
    print("=" * 80 + "\n")
    
    trainer.fit(trainer_module, train_loader, val_loader)
    
    print("\n" + "=" * 80)
    print("Training complete!")
    print(f"Best model saved to: {args.checkpoint_dir}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Tennis Match Prediction Model")
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data/jeffsackmann/tennis_atp',
                        help='Directory containing ATP match data')
    parser.add_argument('--start_year', type=int, default=2000,
                        help='Starting year for match data')
    parser.add_argument('--end_year', type=int, default=2024,
                        help='Ending year for match data')
    parser.add_argument('--min_matches', type=int, default=10,
                        help='Minimum matches per player to include')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Validation set ratio')
    parser.add_argument('--time_based_split', action='store_true', default=True,
                        help='Use time-based train/val split')
    
    # Model parameters
    parser.add_argument('--emb_dim', type=int, default=64,
                        help='Player embedding dimension')
    parser.add_argument('--height_bins', type=int, default=14,
                        help='Number of bins for height encoding')
    parser.add_argument('--token_dim', type=int, default=128,
                        help='Transformer token dimension')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of dataloader workers')
    parser.add_argument('--precision', type=str, default='32',
                        choices=['16', '32', 'bf16'],
                        help='Training precision')
    
    # Paths
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Logging directory')
    parser.add_argument('--mappings_path', type=str, default='data/player_mappings.pkl',
                        help='Path to save player mappings')
    
    args = parser.parse_args()
    main(args)
