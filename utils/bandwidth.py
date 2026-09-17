import numpy as np
import torch

class BandwidthSimulator:
    """
    Bandwidth Simulation Protocol for 6G ITS Network Channels:
    - Stochastic uniform sampling B ~ U(b_min, b_max) for training.
    - Static evaluation levels B in {5, 10, 20, 50} Mbps.
    - Dynamic stress test simulator B(t) in [2, 10] Mbps over time.
    """
    def __init__(self, b_min=2.0, b_max=50.0, seed=42):
        self.b_min = b_min
        self.b_max = b_max
        self.rng = np.random.RandomState(seed)

    def sample_training_bandwidth(self, batch_size=1):
        """
        Samples bandwidth values uniformly from U(b_min, b_max).
        """
        values = self.rng.uniform(self.b_min, self.b_max, size=batch_size)
        return torch.tensor(values, dtype=torch.float32)

    def get_static_levels(self):
        """
        Returns static benchmark bandwidth levels B in {5, 10, 20, 50} Mbps.
        """
        return [5.0, 10.0, 20.0, 50.0]

    def simulate_dynamic_stress_test(self, num_steps=100):
        """
        Generates continuous time-varying bandwidth B(t) in [2.0, 10.0] Mbps
        modulating realistic 6G mobility channel fluctuations over 100 time steps.
        """
        t = np.linspace(0, 10, num_steps)
        # Combination of slow fading and fast Rayleigh-like channel variation
        b_t = 6.0 + 3.0 * np.sin(0.8 * t) + 1.0 * np.cos(2.5 * t) + 0.5 * np.sin(5.0 * t)
        b_t = np.clip(b_t, 2.0, 10.0)
        return b_t
