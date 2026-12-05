import statistics
from collections import deque
from typing import Optional


class ComputationDetector:
    """
    EWMA-based computation straggler detector with self-purifying sliding window.

    Measures forward-pass time (ms) per batch. When the EWMA Z exceeds the
    upper control limit UCL, sets amp_flag=True to activate AMP (FP16 forward).
    Clears amp_flag when Z drops below LCL.

    Input : window_size N, cold-start threshold n_min,
            MAD scale k, EWMA weight ewma_lambda
    Signal: x_t = forward pass time (ms)
    Output: amp_flag (bool) — True means run forward in AMP mode
    """

    def __init__(
        self,
        window_size:  int,
        n_min:        int,
        k:            float,
        ewma_lambda:  float,
    ) -> None:
        self.N     = window_size
        self.n_min = n_min
        self.kl    = k + 1       # LCL multiplier
        self.ku    = k - 1.5     # UCL multiplier
        self.lam   = ewma_lambda

        self.W: deque            = deque(maxlen=window_size)
        self.Z: Optional[float]  = None
        self.amp_flag: bool      = False
        self.UCL: float          = float('inf')
        self.LCL: float          = 0.0
        self.filled: bool        = False

    def update(self, x_t: float) -> bool:
        """
        Ingest one forward-pass time x_t (milliseconds). Returns amp_flag.
        """
        # EWMA
        if self.Z is None:
            self.Z = x_t
        else:
            self.Z = self.lam * x_t + (1.0 - self.lam) * self.Z

        if self.amp_flag:
            if self.Z < self.LCL:
                self.amp_flag = False
        else:
            if not self.filled:
                self.filled = len(self.W) >= self.n_min

            if self.filled and self.Z > self.UCL:
                self.amp_flag = True
            else:
                self.W.append(x_t)
                if self.filled:
                    self._recompute_thresholds()

        return self.amp_flag

    def _recompute_thresholds(self) -> None:
        data = list(self.W)
        m    = statistics.median(data)
        mad  = statistics.median([abs(x - m) for x in data])
        self.UCL = m + self.ku * mad
        self.LCL = max(0.0, m - self.kl * mad)

    def state_dict(self) -> dict:
        return {
            'W':        list(self.W),
            'Z':        self.Z,
            'amp_flag': self.amp_flag,
            'UCL':      self.UCL,
            'LCL':      self.LCL,
            'filled':   self.filled,
        }

    def load_state_dict(self, d: dict) -> None:
        self.W        = deque(d['W'], maxlen=self.N)
        self.Z        = d['Z']
        self.amp_flag = d['amp_flag']
        self.UCL      = d['UCL']
        self.LCL      = d['LCL']
        self.filled   = d.get('filled', len(self.W) >= self.n_min)
