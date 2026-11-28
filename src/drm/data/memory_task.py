"""A seeded passcode-recall task with disjoint symbol and distractor alphabets."""
import torch


def memory_gap(batch_size: int = 32, gap: int = 20, vocab_size: int = 16,
               seed: int = 42, device: str = "cpu"):
    """Return inputs and final-position-only targets, both [batch,gap+2].

    EOT=0, query=1, target symbols occupy the lower half of IDs >=2, and
    distractors occupy the upper half. The initial passcode never accidentally
    recurs among distractors. The last input is the recall query; only that
    output is supervised. Unsupervised targets have PyTorch's ignore ID -100.
    """
    if batch_size < 1 or gap < 0 or vocab_size < 6:
        raise ValueError("positive batch, nonnegative gap and vocab_size >=6 required")
    generator = torch.Generator().manual_seed(seed)
    split = 2 + (vocab_size - 2) // 2
    symbols = torch.randint(2, split, (batch_size, 1), generator=generator)
    distractors = torch.randint(split, vocab_size, (batch_size, gap), generator=generator)
    query = torch.ones(batch_size, 1, dtype=torch.long)
    inputs = torch.cat((symbols, distractors, query), dim=1)
    targets = torch.full_like(inputs, -100)
    targets[:, -1] = symbols[:, 0]
    return inputs.to(device), targets.to(device)


generate_memory_gap = memory_gap
