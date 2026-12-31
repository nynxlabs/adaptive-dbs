"""The values we took from the paper for its simulations, with where each is printed.

Weerasinghe, Duchet, Cagnan, Brown, Bick & Bogacz 2019, PLOS Comput Biol 15:e1006575 (CC BY 4.0).
"""
from .response import Fourier

N = 3000            # oscillators ("Simplified response curves")
DT_S = 0.001        # Euler step, "delta t ~ 0.001"; we didn't find a time unit and read seconds
OMEGA0 = 30.0       # centre of the Cauchy natural frequencies; rad/s in our reading, 4.8 Hz
GAMMA = 1.0         # their half width
INTENSITY = 0.04    # I, "~ 0.04"

Z_FIRST = Fourier(b=(-1.0,))                # Fig. 2: Z = -sin(theta)
Z_THIRD = Fourier(b=(0.0, 0.0, -1.0))       # Fig. 4: Z = -sin(3 theta)
Z_FRACTION = Fourier(a0=2.0, b=(-1.0,))     # Fig. 14: Z = 1 - sin(theta); a0 / 2 is the constant (Eq. 24)
N_FRACTION, INTENSITY_FRACTION = 1000, 300.0  # Fig. 14 and its text

RHO_FIG4 = (0.35, 0.70, 0.90)   # named in the text about Fig. 4a
RHO_FIG7 = (0.4, 0.6, 0.8)      # "Relationship between averaged response curves"
CURVES_FIG7 = 30                # averaged curves per number of harmonics, which runs 1 to 4

# S1 Appendix, Table 1: uniform ranges; omega0 and gamma in Hz, k and sigma without units
S1_RANGES = {"k": (1.0, 10.0), "omega0_hz": (4.0, 12.0), "gamma_hz": (0.0, 1.0), "sigma": (1.0, 5.0)}
S1_TRIALS = 1000
