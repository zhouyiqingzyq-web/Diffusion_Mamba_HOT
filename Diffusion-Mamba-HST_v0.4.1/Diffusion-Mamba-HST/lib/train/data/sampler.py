"""Optional domain-balanced training examples."""
import torch

def domain_sampling_weights(dataset):
    """Inverse training-example counts per declared sensor domain, no label/test use."""
    from collections import Counter
    domains=[dataset.seqs[i].get("domain","unknown") for i,_ in dataset.pairs]
    if any(d=="unknown" for d in domains):raise ValueError("domain-balanced sampling requires explicit domain metadata")
    counts=Counter(domains)
    return torch.tensor([1/counts[d] for d in domains],dtype=torch.double),dict(counts)

