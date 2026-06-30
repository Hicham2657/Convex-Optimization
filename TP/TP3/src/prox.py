import numpy as np
from src.simprox import SimulatorProx
from src.algos import Descent


class Proximal(Descent):

    def __init__(
        self,
        nsteps: int,
        oracle: SimulatorProx,
        start: np.ndarray,
        lr: float = 1e-3,
        prec: float = 1e-6
    ):
        super().__init__(nsteps, oracle, start)
        self.lr = lr
        self.prec = prec
        self.last_x = None

    def stop(self, f, g, h, it: int) -> bool:
        # stop when the change in x is negligible
        del f, g, h, it
        if self.last_x is None:
            return False
        relative = self.prec 
        absolute = self.prec * 1e-3 

        difference = np.abs(self.x - self.last_x)
        is_close = np.all(difference <= (absolute + relative * np.abs(self.last_x)))

        return bool(is_close)

    def update(self, f, g, h):
        # update x using the proximal operator
        del f, h
        self.last_x = np.copy(self.x)
        y = self.x - self.lr * g
        self.x = self.oracle.g_prox(y, self.lr) # du fichier logistic.py
        return self.x