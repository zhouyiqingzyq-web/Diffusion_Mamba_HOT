"""Training actor contract: network forward + task objective + diagnostics."""
from abc import ABC, abstractmethod

class BaseActor(ABC):
    def __init__(self, net):
        self.net=net
        self.last_stats=[]

    @abstractmethod
    def __call__(self, batch):
        """Return (differentiable scalar loss, status dictionary)."""
        raise NotImplementedError

    def train(self, mode=True):
        self.net.train(mode)
        return self
