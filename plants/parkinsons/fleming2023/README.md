# plants/parkinsons/fleming2023

> **in progress. a difference here may well be ours, not the paper's.**

**One part of a circuit, not a circuit you can run.** It's the muscle force stage of Fleming, Senneff & Lowery (2023, J Neural Eng
20:056029, CC BY 4.0, [doi](https://doi.org/10.1088/1741-2552/acfbfa)), written from the paper. It turns the spike times of 100
motoneurons into force, in mN (Eq. 11 and 12).

It's built, and it hasn't been compared with anything yet. We're also still checking the gain we use for units that fire fast,
so don't rest a result on it. The motoneurons that would drive it aren't here.
[The controller's page](../../../controllers/parkinsons/fleming2023/README.md) says what else we have from this paper, and what's missing.

```python
import numpy as np
from plants.parkinsons.fleming2023 import muscle_force

t = np.arange(0, 1000.0)                            # ms
spikes = [np.arange(0, 1000.0, 100.0)] * 100        # every unit fires ten times a second
print(muscle_force(spikes, t).max())                # mN
```

Tests: `test_force.py`.
