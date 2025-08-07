"""
Variational Autoencoder (VAE) for generating synthetic agricultural data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class AgriculturalVAE(nn.Module):
    """
    Variational Autoencoder for agricultural data generation.
    Handles mixed data types (categorical and numerical).
    """
    
    def __init__(
        self,
        input_dim: int,
        categorical_dims: List[int],
        numerical_dims: int,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        dropout: float = 0.2
    ):
        super(AgriculturalVAE, self).__init__()
        
        self.input_dim = input_dim
        self.categorical_dims = categorical_dims
        self.numerical_dims = numerical_dims
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Latent space parameters
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_var = nn.Linear(hidden_dim // 2, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim)
        )
        
        # Categorical output heads
        self.categorical_heads = nn.ModuleList([
            nn.Linear(hidden_dim, dim) for dim in categorical_dims
        ])
        
        # Numerical output head
        self.numerical_head = nn.Linear(hidden_dim, numerical_dims)
        
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent space."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_var(h)
        return mu, log_var
    
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Decode latent representation to output."""
        h = self.decoder(z)
        
        # Categorical outputs
        categorical_outputs = {}
        for i, head in enumerate(self.categorical_heads):
            categorical_outputs[f'cat_{i}'] = F.softmax(head(h), dim=-1)
        
        # Numerical outputs
        numerical_output = self.numerical_head(h)
        
        return {
            'categorical': categorical_outputs,
            'numerical': numerical_output
        }
    
    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Forward pass."""
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var


class AgriculturalVAETrainer:
    """Trainer for the Agricultural VAE model."""
    
    def __init__(
        self,
        model: AgriculturalVAE,
        learning_rate: float = 1e-3,
        beta: float = 1.0
    ):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.beta = beta  # Weight for KL divergence
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
    def categorical_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute categorical cross-entropy loss."""
        return F.cross_entropy(pred, target)
    
    def numerical_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute MSE loss for numerical variables."""
        return F.mse_loss(pred, target)
    
    def kl_loss(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Compute KL divergence loss."""
        return -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    def reconstruction_loss(
        self,
        pred: Dict[str, torch.Tensor],
        target: torch.Tensor,
        categorical_indices: List[int],
        numerical_indices: List[int]
    ) -> torch.Tensor:
        """Compute total reconstruction loss."""
        total_loss = 0.0
        
        # Categorical loss
        for i, (start_idx, end_idx) in enumerate(categorical_indices):
            cat_pred = pred['categorical'][f'cat_{i}']
            cat_target = target[:, start_idx:end_idx].argmax(dim=1)
            total_loss += self.categorical_loss(cat_pred, cat_target)
        
        # Numerical loss
        num_pred = pred['numerical']
        num_target = target[:, numerical_indices]
        total_loss += self.numerical_loss(num_pred, num_target)
        
        return total_loss
    
    def train_step(
        self,
        batch: torch.Tensor,
        categorical_indices: List[int],
        numerical_indices: List[int]
    ) -> Dict[str, float]:
        """Single training step."""
        self.model.train()
        self.optimizer.zero_grad()
        
        batch = batch.to(self.device)
        
        # Forward pass
        pred, mu, log_var = self.model(batch)
        
        # Compute losses
        recon_loss = self.reconstruction_loss(pred, batch, categorical_indices, numerical_indices)
        kl_loss = self.kl_loss(mu, log_var)
        
        # Total loss
        total_loss = recon_loss + self.beta * kl_loss
        
        # Backward pass
        total_loss.backward()
        self.optimizer.step()
        
        return {
            'total_loss': total_loss.item(),
            'reconstruction_loss': recon_loss.item(),
            'kl_loss': kl_loss.item()
        }
    
    def train(
        self,
        train_loader: DataLoader,
        categorical_indices: List[int],
        numerical_indices: List[int],
        epochs: int = 100,
        verbose: bool = True
    ) -> List[Dict[str, float]]:
        """Train the model."""
        history = []
        
        for epoch in range(epochs):
            epoch_losses = {'total_loss': 0.0, 'reconstruction_loss': 0.0, 'kl_loss': 0.0}
            num_batches = 0
            
            for batch in train_loader:
                losses = self.train_step(batch[0], categorical_indices, numerical_indices)
                
                for key in epoch_losses:
                    epoch_losses[key] += losses[key]
                num_batches += 1
            
            # Average losses
            for key in epoch_losses:
                epoch_losses[key] /= num_batches
            
            history.append(epoch_losses)
            
            if verbose and (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}: "
                          f"Total Loss: {epoch_losses['total_loss']:.4f}, "
                          f"Recon Loss: {epoch_losses['reconstruction_loss']:.4f}, "
                          f"KL Loss: {epoch_losses['kl_loss']:.4f}")
        
        return history


class AgriculturalDataGenerator:
    """Generate synthetic agricultural data using trained VAE."""
    
    def __init__(self, model: AgriculturalVAE, processor):
        self.model = model
        self.processor = processor
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
    def generate_samples(self, n_samples: int = 1000) -> pd.DataFrame:
        """Generate synthetic agricultural data samples."""
        self.model.eval()
        
        with torch.no_grad():
            # Generate random latent vectors
            z = torch.randn(n_samples, self.model.latent_dim).to(self.device)
            
            # Decode to get synthetic data
            pred = self.model.decode(z)
            
            # Convert to DataFrame
            synthetic_data = self._convert_to_dataframe(pred, n_samples)
            
        return synthetic_data
    
    def _convert_to_dataframe(self, pred: Dict[str, torch.Tensor], n_samples: int) -> pd.DataFrame:
        """Convert model predictions to DataFrame."""
        data = {}
        
        # Convert categorical predictions
        soil_types = ['clay', 'loam', 'sandy', 'silt']
        crop_types = ['wheat', 'rice', 'maize', 'cotton', 'sugarcane']
        
        # Soil type
        soil_probs = pred['categorical']['cat_0'].cpu().numpy()
        data['soil_type'] = [soil_types[np.argmax(probs)] for probs in soil_probs]
        
        # Crop type
        crop_probs = pred['categorical']['cat_1'].cpu().numpy()
        data['crop_type'] = [crop_types[np.argmax(probs)] for probs in crop_probs]
        
        # Numerical variables
        numerical_values = pred['numerical'].cpu().numpy()
        data['rainfall_mm'] = numerical_values[:, 0]
        data['temperature_C'] = numerical_values[:, 1]
        data['fertilizer_kg'] = numerical_values[:, 2]
        data['pesticide_ml'] = numerical_values[:, 3]
        
        # Generate yield based on the synthetic inputs
        data['yield_kg_per_acre'] = self._calculate_yield(data)
        
        return pd.DataFrame(data)
    
    def _calculate_yield(self, data: Dict[str, List]) -> List[float]:
        """Calculate yield based on synthetic inputs using a simple model."""
        yields = []
        
        for i in range(len(data['rainfall_mm'])):
            base_yield = 2000
            rainfall_factor = data['rainfall_mm'][i] / 800
            temp_factor = 1 - 0.02 * abs(data['temperature_C'][i] - 25)
            fertilizer_factor = 1 + 0.001 * data['fertilizer_kg'][i]
            
            yield_val = base_yield * rainfall_factor * temp_factor * fertilizer_factor
            yield_val = max(yield_val, 100)  # Ensure minimum yield
            
            yields.append(yield_val)
        
        return yields


def prepare_data_for_vae(df: pd.DataFrame, processor) -> Tuple[torch.Tensor, List[int], List[int]]:
    """Prepare data for VAE training."""
    # Preprocess data
    df_processed = processor.preprocess_data(df)
    
    # Convert to tensor
    data_tensor = torch.FloatTensor(df_processed.values)
    
    # Define categorical and numerical indices
    categorical_indices = [(0, 4), (4, 9)]  # soil_type, crop_type
    numerical_indices = [9, 10, 11, 12]  # rainfall, temperature, fertilizer, pesticide
    
    return data_tensor, categorical_indices, numerical_indices 