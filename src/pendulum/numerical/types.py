from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
State: TypeAlias = FloatArray
Derivative: TypeAlias = Callable[[float, State], State]
HistoryLookup: TypeAlias = Callable[[float], State]
DelayedDerivative: TypeAlias = Callable[[float, State, HistoryLookup], State]
StepResult: TypeAlias = tuple[float, State]
StepMethod: TypeAlias = Callable[[Derivative, float, State, float], StepResult]


@dataclass(slots=True)
class Simulation:
    """Time samples and corresponding state vectors from an integration"""

    times: FloatArray
    states: FloatArray
