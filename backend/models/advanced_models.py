"""
Advanced machine learning models for fraud detection.
Includes LSTM, CNN, GNN, and other architectures.
"""
from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool

class LSTMFraudDetector(tf.keras.Model):
    """LSTM-based model for sequential fraud detection."""
    
    def __init__(self, input_shape: Tuple[int, int], num_classes: int = 2):
        super().__init__()
        self.lstm1 = layers.LSTM(128, return_sequences=True, input_shape=input_shape)
        self.dropout1 = layers.Dropout(0.3)
        self.lstm2 = layers.LSTM(64, return_sequences=False)
        self.dropout2 = layers.Dropout(0.2)
        self.dense1 = layers.Dense(32, activation='relu')
        self.output_layer = layers.Dense(num_classes, activation='softmax')
        
    def call(self, inputs, training=False):
        x = self.lstm1(inputs)
        x = self.dropout1(x, training=training)
        x = self.lstm2(x)
        x = self.dropout2(x, training=training)
        x = self.dense1(x)
        return self.output_layer(x)

class CNNFraudDetector(tf.keras.Model):
    """CNN-based model for pattern recognition in transaction data."""
    
    def __init__(self, input_shape: Tuple[int, int], num_classes: int = 2):
        super().__init__()
        self.conv1 = layers.Conv1D(64, 3, activation='relu', input_shape=input_shape)
        self.pool1 = layers.MaxPooling1D(2)
        self.conv2 = layers.Conv1D(128, 3, activation='relu')
        self.pool2 = layers.GlobalAveragePooling1D()
        self.dropout = layers.Dropout(0.3)
        self.dense1 = layers.Dense(64, activation='relu')
        self.output_layer = layers.Dense(num_classes, activation='softmax')
        
    def call(self, inputs, training=False):
        x = self.conv1(inputs)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.dropout(x, training=training)
        x = self.dense1(x)
        return self.output_layer(x)

class GNNModel(torch.nn.Module):
    """Graph Neural Network for fraud detection in transaction networks."""
    
    def __init__(self, num_node_features: int, hidden_channels: int = 64, num_classes: int = 2):
        super().__init__()
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.lin = torch.nn.Linear(hidden_channels, num_classes)
        
    def forward(self, x, edge_index, batch=None):
        # Node embeddings
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = self.conv3(x, edge_index)
        
        # Graph-level prediction
        if batch is not None:
            x = global_mean_pool(x, batch)
        
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin(x)
        return F.log_softmax(x, dim=-1)

class TransformerFraudDetector(tf.keras.Model):
    """Transformer-based model for fraud detection with attention mechanisms."""
    
    def __init__(self, num_features: int, num_heads: int = 4, num_blocks: int = 2, 
                 d_model: int = 64, dff: int = 128, rate: float = 0.1, num_classes: int = 2):
        super().__init__()
        
        self.embedding = layers.Dense(d_model, activation='relu')
        self.pos_encoding = self.positional_encoding(d_model)
        
        self.blocks = [
            self.transformer_block(d_model, num_heads, dff, rate) 
            for _ in range(num_blocks)
        ]
        
        self.global_pool = layers.GlobalAveragePooling1D()
        self.dropout = layers.Dropout(rate)
        self.dense1 = layers.Dense(dff, activation='relu')
        self.output_layer = layers.Dense(num_classes, activation='softmax')
    
    def call(self, inputs, training=False):
        # Input shape: (batch_size, seq_len, num_features)
        x = self.embedding(inputs)  # (batch_size, seq_len, d_model)
        
        # Add positional encoding
        seq_len = tf.shape(x)[1]
        x += self.pos_encoding[tf.newaxis, :seq_len, :]
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, training=training)
        
        # Global pooling and classification
        x = self.global_pool(x)  # (batch_size, d_model)
        x = self.dropout(x, training=training)
        x = self.dense1(x)
        return self.output_layer(x)
    
    def transformer_block(self, d_model, num_heads, dff, rate=0.1):
        inputs = tf.keras.Input(shape=(None, d_model))
        
        # Multi-head self attention
        attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model//num_heads)
        attn_output = attention(inputs, inputs)
        attn_output = layers.Dropout(rate)(attn_output)
        out1 = layers.LayerNormalization(epsilon=1e-6)(inputs + attn_output)
        
        # Feed-forward network
        ffn = tf.keras.Sequential([
            layers.Dense(dff, activation='relu'),
            layers.Dense(d_model)
        ])
        ffn_output = ffn(out1)
        ffn_output = layers.Dropout(rate)(ffn_output)
        out2 = layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)
        
        return tf.keras.Model(inputs=inputs, outputs=out2)
    
    def positional_encoding(self, d_model, max_len=1000):
        position = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        
        pos_encoding = np.zeros((max_len, d_model))
        pos_encoding[:, 0::2] = np.sin(position * div_term)
        pos_encoding[:, 1::2] = np.cos(position * div_term)
        
        return tf.cast(pos_encoding, dtype=tf.float32)

class MultiModalFraudDetector(tf.keras.Model):
    """Multi-modal model combining tabular, text, and graph data."""
    
    def __init__(self, tabular_input_shape: Tuple[int], text_vocab_size: int = 10000, 
                 embedding_dim: int = 64, num_classes: int = 2):
        super().__init__()
        
        # Tabular data branch
        self.tabular_dense1 = layers.Dense(64, activation='relu')
        self.tabular_dense2 = layers.Dense(32, activation='relu')
        self.tabular_dropout = layers.Dropout(0.2)
        
        # Text data branch
        self.text_embedding = layers.Embedding(text_vocab_size, embedding_dim)
        self.text_conv1d = layers.Conv1D(64, 3, activation='relu')
        self.text_pooling = layers.GlobalMaxPooling1D()
        
        # Combined layers
        self.combined_dense1 = layers.Dense(64, activation='relu')
        self.combined_dense2 = layers.Dense(32, activation='relu')
        self.output_layer = layers.Dense(num_classes, activation='softmax')
    
    def call(self, inputs, training=False):
        # Unpack inputs
        tabular_input, text_input = inputs
        
        # Process tabular data
        x1 = self.tabular_dense1(tabular_input)
        x1 = self.tabular_dropout(x1, training=training)
        x1 = self.tabular_dense2(x1)
        
        # Process text data
        x2 = self.text_embedding(text_input)
        x2 = self.text_conv1d(x2)
        x2 = self.text_pooling(x2)
        
        # Combine features
        x = tf.concat([x1, x2], axis=1)
        x = self.combined_dense1(x)
        x = self.combined_dropout(x, training=training)
        x = self.combined_dense2(x)
        
        return self.output_layer(x)

class QuantumGNN(torch.nn.Module):
    """Quantum Graph Neural Network for fraud detection."""
    
    def __init__(self, num_node_features: int, hidden_channels: int = 64, 
                 num_quantum_layers: int = 2, num_classes: int = 2):
        super().__init__()
        
        # Classical GNN part
        self.conv1 = GATConv(num_node_features, hidden_channels, heads=2)
        self.conv2 = GATConv(hidden_channels * 2, hidden_channels, heads=1)
        
        # Quantum-inspired transformations
        self.quantum_layers = torch.nn.ModuleList([
            self.quantum_layer(hidden_channels, hidden_channels)
            for _ in range(num_quantum_layers)
        ])
        
        # Final classification layer
        self.classifier = torch.nn.Linear(hidden_channels, num_classes)
    
    def quantum_layer(self, in_features: int, out_features: int) -> torch.nn.Module:
        """Create a quantum-inspired layer with random rotations and entanglements."""
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, out_features),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(out_features),
            torch.nn.Dropout(0.2)
        )
    
    def forward(self, x, edge_index, batch=None):
        # Classical GNN part
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        
        # Graph-level representation
        if batch is not None:
            x = global_mean_pool(x, batch)
        
        # Quantum-inspired transformations
        for layer in self.quantum_layers:
            x = layer(x)
        
        # Final classification
        return F.log_softmax(self.classifier(x), dim=-1)

def create_advanced_ensemble(input_shapes: Dict[str, Tuple], num_classes: int = 2) -> tf.keras.Model:
    """Create an ensemble of advanced models."""
    # Input layers for different data types
    tabular_input = tf.keras.Input(shape=input_shapes['tabular'], name='tabular_input')
    sequence_input = tf.keras.Input(shape=input_shapes['sequence'], name='sequence_input')
    
    # Create individual models
    lstm_model = LSTMFraudDetector(input_shapes['sequence'], num_classes)
    cnn_model = CNNFraudDetector(input_shapes['sequence'], num_classes)
    transformer_model = TransformerFraudDetector(
        input_shapes['sequence'][-1], 
        num_heads=4, 
        num_blocks=2,
        num_classes=num_classes
    )
    
    # Get model outputs
    lstm_out = lstm_model(sequence_input)
    cnn_out = cnn_model(sequence_input)
    transformer_out = transformer_model(sequence_input)
    
    # Stack and combine outputs
    combined = layers.Concatenate()([tabular_input, lstm_out, cnn_out, transformer_out])
    x = layers.Dense(64, activation='relu')(combined)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    # Create and return ensemble model
    return tf.keras.Model(
        inputs=[tabular_input, sequence_input],
        outputs=outputs,
        name='advanced_ensemble'
    )
