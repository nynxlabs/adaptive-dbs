"""On/off adaptive DBS with a single beta threshold and ramps (Little et al. 2013 and 2016); see README.md."""
from .ramped_threshold import Bilateral, RampedThreshold, shared_band

__all__ = ["Bilateral", "RampedThreshold", "shared_band"]
