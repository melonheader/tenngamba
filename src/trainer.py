import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import numpy as np
from torchmetrics.classification import (
    BinaryAccuracy, MulticlassAccuracy,
    BinaryAUROC, BinaryAveragePrecision,
    MulticlassAUROC, MulticlassAveragePrecision
)
from sklearn.metrics import roc_curve, precision_recall_curve, auc
import matplotlib.pyplot as plt
import io
from PIL import Image


class TennisMatchTrainer(pl.LightningModule):
    def __init__(self, model, lr=1e-3, weight_decay=1e-4):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay

        self.bce_loss = nn.BCEWithLogitsLoss()
        # Add label smoothing to prevent overconfident predictions
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

        # Winner prediction metrics
        self.train_winner_acc = BinaryAccuracy()
        self.val_winner_acc = BinaryAccuracy()
        self.val_winner_auroc = BinaryAUROC()
        self.val_winner_auprc = BinaryAveragePrecision()
        
        # Complexity prediction metrics
        self.train_complexity_acc = MulticlassAccuracy(num_classes=4)
        self.val_complexity_acc = MulticlassAccuracy(num_classes=4)
        self.val_complexity_auroc = MulticlassAUROC(num_classes=4, average='macro')
        self.val_complexity_auprc = MulticlassAveragePrecision(num_classes=4, average='macro')
        
        # For ROC/PRC curves
        self.validation_step_outputs = []
        
        # Save hyperparameters
        self.save_hyperparameters(ignore=['model'])

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def training_step(self, batch, batch_idx):
        outputs = self.model(
            batch['player_a'], batch['player_b'],
            F.one_hot(batch['surface'], num_classes=4).float(),
            F.one_hot(batch['court'], num_classes=2).float(),
            batch['age_a'],  # Player A age
            batch['age_b']   # Player B age
        )

        winner_logit = outputs['winner_logit']
        complexity_logits = outputs['complexity_logits']

        winner_loss = self.bce_loss(winner_logit, batch['winner'].float())
        complexity_loss = self.ce_loss(complexity_logits, batch['complexity'].long())
        total_loss = winner_loss + complexity_loss

        # Calculate predictions
        winner_probs = torch.sigmoid(winner_logit)
        complexity_preds = complexity_logits.argmax(dim=-1)
        
        # Update metrics
        self.train_winner_acc(winner_probs, batch['winner'].int())
        self.train_complexity_acc(complexity_preds, batch['complexity'].long())

        # Log losses (per batch for real-time tracking)
        self.log('train/winner_loss', winner_loss, on_step=True, on_epoch=True, prog_bar=False)
        self.log('train/complexity_loss', complexity_loss, on_step=True, on_epoch=True, prog_bar=False)
        self.log('train/total_loss', total_loss, on_step=True, on_epoch=True, prog_bar=True)
        
        # Log accuracies (per batch for real-time tracking)
        self.log('train/winner_acc', self.train_winner_acc, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/complexity_acc', self.train_complexity_acc, on_step=True, on_epoch=True, prog_bar=False)

        return total_loss

    def validation_step(self, batch, batch_idx):
        outputs = self.model(
            batch['player_a'], batch['player_b'],
            F.one_hot(batch['surface'], num_classes=4).float(),
            F.one_hot(batch['court'], num_classes=2).float(),
            batch['age_a'],  # Player A age
            batch['age_b']   # Player B age
        )

        winner_logit = outputs['winner_logit']
        complexity_logits = outputs['complexity_logits']

        winner_loss = self.bce_loss(winner_logit, batch['winner'].float())
        complexity_loss = self.ce_loss(complexity_logits, batch['complexity'].long())
        total_loss = winner_loss + complexity_loss

        # Calculate predictions
        winner_probs = torch.sigmoid(winner_logit)
        complexity_probs = torch.softmax(complexity_logits, dim=-1)
        complexity_preds = complexity_logits.argmax(dim=-1)
        
        # Update metrics
        self.val_winner_acc(winner_probs, batch['winner'].int())
        self.val_complexity_acc(complexity_preds, batch['complexity'].long())
        self.val_winner_auroc(winner_probs, batch['winner'].int())
        self.val_winner_auprc(winner_probs, batch['winner'].int())
        self.val_complexity_auroc(complexity_probs, batch['complexity'].long())
        self.val_complexity_auprc(complexity_probs, batch['complexity'].long())

        # Store outputs for ROC/PRC curves
        self.validation_step_outputs.append({
            'winner_probs': winner_probs.detach().cpu(),
            'winner_targets': batch['winner'].detach().cpu(),
            'complexity_probs': complexity_probs.detach().cpu(),
            'complexity_targets': batch['complexity'].detach().cpu()
        })

        # Log losses
        self.log('val/winner_loss', winner_loss, prog_bar=False)
        self.log('val/complexity_loss', complexity_loss, prog_bar=False)
        self.log('val/total_loss', total_loss, prog_bar=True)
        
        # Log accuracies
        self.log('val/winner_acc', self.val_winner_acc, prog_bar=True)
        self.log('val/complexity_acc', self.val_complexity_acc, prog_bar=False)
        
        # Log AUCs
        self.log('val/winner_auroc', self.val_winner_auroc, prog_bar=False)
        self.log('val/winner_auprc', self.val_winner_auprc, prog_bar=False)
        self.log('val/complexity_auroc', self.val_complexity_auroc, prog_bar=False)
        self.log('val/complexity_auprc', self.val_complexity_auprc, prog_bar=False)
    
    def on_validation_epoch_end(self):
        """Generate and log ROC/PRC curves at end of validation epoch"""
        if not self.validation_step_outputs:
            return
        
        # Concatenate all outputs
        winner_probs = torch.cat([x['winner_probs'] for x in self.validation_step_outputs]).numpy()
        winner_targets = torch.cat([x['winner_targets'] for x in self.validation_step_outputs]).numpy()
        complexity_probs = torch.cat([x['complexity_probs'] for x in self.validation_step_outputs]).numpy()
        complexity_targets = torch.cat([x['complexity_targets'] for x in self.validation_step_outputs]).numpy()
        
        # Create ROC curve for winner prediction
        fig_roc = self._plot_roc_curve(winner_targets, winner_probs, 'Winner Prediction')
        self.logger.experiment.add_figure('val/winner_roc_curve', fig_roc, self.current_epoch)
        plt.close(fig_roc)
        
        # Create PRC curve for winner prediction
        fig_prc = self._plot_prc_curve(winner_targets, winner_probs, 'Winner Prediction')
        self.logger.experiment.add_figure('val/winner_prc_curve', fig_prc, self.current_epoch)
        plt.close(fig_prc)
        
        # Create ROC curves for complexity prediction (one-vs-rest)
        fig_roc_comp = self._plot_multiclass_roc_curve(complexity_targets, complexity_probs)
        self.logger.experiment.add_figure('val/complexity_roc_curve', fig_roc_comp, self.current_epoch)
        plt.close(fig_roc_comp)
        
        # Clear stored outputs
        self.validation_step_outputs.clear()
    
    def _plot_roc_curve(self, targets, probs, title):
        """Plot ROC curve for binary classification"""
        fpr, tpr, _ = roc_curve(targets, probs)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'{title} - ROC Curve')
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        return fig
    
    def _plot_prc_curve(self, targets, probs, title):
        """Plot Precision-Recall curve for binary classification"""
        precision, recall, _ = precision_recall_curve(targets, probs)
        pr_auc = auc(recall, precision)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, color='darkorange', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'{title} - Precision-Recall Curve')
        ax.legend(loc="lower left")
        ax.grid(alpha=0.3)
        return fig
    
    def _plot_multiclass_roc_curve(self, targets, probs):
        """Plot ROC curves for multiclass (complexity) classification"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        class_names = ['Quick (0-18)', 'Normal (19-24)', 'Long (25-30)', 'Very Long (31+)']
        colors = ['blue', 'green', 'orange', 'red']
        
        for i, (class_name, color) in enumerate(zip(class_names, colors)):
            # One-vs-rest
            binary_targets = (targets == i).astype(int)
            class_probs = probs[:, i]
            
            fpr, tpr, _ = roc_curve(binary_targets, class_probs)
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, color=color, lw=2, label=f'{class_name} (AUC = {roc_auc:.3f})')
        
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Complexity Prediction - ROC Curves (One-vs-Rest)')
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        return fig

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=self.lr,
            weight_decay=self.weight_decay  # Use higher weight_decay to combat overfitting
        )
        
        # Learning rate scheduler - reduce patience to stop overfitting earlier
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3  # Reduced from 5 to adapt faster
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val/total_loss',
                'interval': 'epoch',
                'frequency': 1
            }
        }
    
    def on_before_optimizer_step(self, optimizer):
        """Clip gradients to prevent exploding gradients"""
        # Gradient clipping helps with training stability
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
    
    def predict_match(self, player_a_idx, player_b_idx, surface, court, age_a=0.0, age_b=0.0, n_samples=30):
        """Make a prediction for a single match with uncertainty estimation
        
        Args:
            player_a_idx: Index of player A
            player_b_idx: Index of player B
            surface: Surface type (0=Hard, 1=Clay, 2=Grass, 3=Carpet)
            court: Court type (0=Outdoor, 1=Indoor)
            age_a: Normalized age of player A (default 0.0 = 25 years old)
            age_b: Normalized age of player B (default 0.0 = 25 years old)
            n_samples: Number of MC dropout samples for uncertainty (default: 30)
        
        Returns:
            Dictionary with 'winner_prob', 'complexity_class', and uncertainty measures
        """
        # Prepare inputs
        pa = torch.tensor([player_a_idx], dtype=torch.long)
        pb = torch.tensor([player_b_idx], dtype=torch.long)
        surf = F.one_hot(torch.tensor([surface]), num_classes=4).float()  # 4 surfaces
        ct = F.one_hot(torch.tensor([court]), num_classes=2).float()
        age_a_t = torch.tensor([age_a], dtype=torch.float32)
        age_b_t = torch.tensor([age_b], dtype=torch.float32)
        
        # Standard prediction (without dropout)
        self.eval()
        with torch.no_grad():
            outputs = self.model(pa, pb, surf, ct, age_a_t, age_b_t)
            winner_prob_mean = torch.sigmoid(outputs['winner_logit']).item()
            complexity_probs_mean = torch.softmax(outputs['complexity_logits'], dim=-1).squeeze().cpu().numpy()
        
        # Monte Carlo Dropout for uncertainty estimation
        self.train()  # Enable dropout
        winner_probs = []
        complexity_dists = []  # Store probability distributions
        
        with torch.no_grad():
            for _ in range(n_samples):
                outputs = self.model(pa, pb, surf, ct, age_a_t, age_b_t)
                winner_probs.append(torch.sigmoid(outputs['winner_logit']).item())
                complexity_dists.append(torch.softmax(outputs['complexity_logits'], dim=-1).squeeze().cpu().numpy())
        
        self.eval()  # Back to eval mode
        
        # Calculate statistics
        winner_probs = torch.tensor(winner_probs)
        complexity_dists = np.array(complexity_dists)  # (n_samples, 4)
        
        winner_prob_std = winner_probs.std().item()
        
        # Complexity predictions - expected class and game range
        complexity_classes = ['0-18 games (Quick)', '19-24 games (Normal)', 
                            '25-30 games (Long)', '31+ games (Very Long)']
        predicted_class = int(complexity_probs_mean.argmax())
        
        # Expected total games (midpoint of each bin)
        bin_midpoints = np.array([15, 21.5, 27.5, 35])
        expected_games = (complexity_probs_mean * bin_midpoints).sum()
        
        # Epistemic uncertainty (model uncertainty)
        epistemic_uncertainty = winner_prob_std
        
        # Aleatoric uncertainty (inherent randomness) - based on entropy
        p = winner_prob_mean
        entropy = -p * torch.log(torch.tensor(p + 1e-8)) - (1 - p) * torch.log(torch.tensor(1 - p + 1e-8))
        aleatoric_uncertainty = entropy.item()
        
        # Total uncertainty
        total_uncertainty = epistemic_uncertainty + aleatoric_uncertainty
        
        # Complexity entropy (uncertainty in complexity prediction)
        complexity_entropy = -(complexity_probs_mean * np.log(complexity_probs_mean + 1e-8)).sum()
        
        return {
            'player_a_win_prob': winner_prob_mean,
            'player_b_win_prob': 1 - winner_prob_mean,
            'expected_total_games': expected_games,
            'complexity_class': predicted_class,
            'complexity_description': complexity_classes[predicted_class],
            'complexity_probs': complexity_probs_mean,  # Probability for each class
            'uncertainty': abs(0.5 - winner_prob_mean),  # Distance from 0.5
            'winner_prob_std': winner_prob_std,  # Standard deviation from MC dropout
            'complexity_entropy': complexity_entropy,  # Uncertainty in complexity
            'epistemic_uncertainty': epistemic_uncertainty,  # Model uncertainty
            'aleatoric_uncertainty': aleatoric_uncertainty,  # Data uncertainty
            'total_uncertainty': total_uncertainty,  # Combined uncertainty
            'confidence': 1 - total_uncertainty  # Overall confidence
        }
