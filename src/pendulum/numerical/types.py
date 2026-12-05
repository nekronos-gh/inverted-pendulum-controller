from collections.abc import Callable

import numpy as np
import numpy.typing as npt

State = npt.NDArray[np.float64]
Derivative = Callable[[float, State], State]
Method = Callable[[Derivative, float, State, float], tuple[float, State]]
