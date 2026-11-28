"""Reproducible lesson and sharded training engines."""
from .loop import TrainConfig, train_model, train_shards

__all__ = ["TrainConfig", "train_model", "train_shards"]
