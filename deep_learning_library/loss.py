"""
A loss function measures how good our predictions are.
We can use this to adjust the parameters of our network.
"""

import numpy as np
from deep_learning_library.tensor import Tensor

class MSE(Loss):
    """
    MSE is mean squared error, although we're just going to do total squared area.
    """
    def loss(self, predicted: Tensor, actual: Tensor) -> float:
        return np.sum((predicted - actual) ** 2)
    
    def grad(self, predicted: Tensor, actual: Tensor) -> Tensor:
        return 2 * (predicted - actual)
    
