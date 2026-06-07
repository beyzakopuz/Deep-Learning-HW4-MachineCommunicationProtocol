"""
dataset.py
==========
Data generation utilities for the learned AWGN communication protocol.

The "dataset" is purely synthetic: messages m are drawn uniformly at random
from the alphabet S = {1, 2, …, 8}^4.
"""

import torch
from torch.utils.data import IterableDataset, DataLoader

from parameters import cfg


class MessageDataset(IterableDataset):
    """
    Infinite iterable dataset that streams random messages.

    Each call to ``__iter__`` yields batches of one-hot encoded messages of
    shape ``(message_length, alphabet_size)``.  The underlying integers are
    also returned so the loss can be computed with CrossEntropyLoss.

    Parameters
    ----------
    batch_size : int
        Number of messages per batch.
    num_batches : int
        How many batches to yield before stopping the iteration
        (one "epoch" worth of data).
    seed : int | None
        Optional RNG seed for reproducibility.
    """

    def __init__(self, batch_size: int, num_batches: int, seed: int | None = None):
        super().__init__()
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.seed = seed

        self.alphabet_size = cfg.channel.alphabet_size
        self.message_length = cfg.channel.message_length

    def __iter__(self):
        """Yield ``num_batches`` batches of randomly sampled messages."""
        rng = torch.Generator()
        if self.seed is not None:
            rng.manual_seed(self.seed)

        for _ in range(self.num_batches):
            # Integer labels: (batch, message_length)  values in [0, alphabet_size)
            labels = torch.randint(
                low=0,
                high=self.alphabet_size,
                size=(self.batch_size, self.message_length),
                generator=rng,
            )
            # One-hot: (batch, message_length, alphabet_size)
            one_hot = torch.zeros(
                self.batch_size, self.message_length, self.alphabet_size
            )
            one_hot.scatter_(2, labels.unsqueeze(-1), 1.0)

            yield labels, one_hot  # (B, L), (B, L, A)


def get_dataloader(
    batch_size: int,
    num_batches: int,
    seed: int | None = None,
) -> DataLoader:
    """
    Construct a DataLoader wrapping a ``MessageDataset``.

    Parameters
    ----------
    batch_size : int
    num_batches : int
    seed : int | None

    Returns
    -------
    DataLoader
        Yields ``(labels, one_hot)`` tuples.
    """
    dataset = MessageDataset(batch_size=batch_size, num_batches=num_batches, seed=seed)
    # num_workers=0 because the dataset is tiny in-memory computation
    return DataLoader(dataset, batch_size=None, num_workers=0)
