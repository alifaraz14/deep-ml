import numpy as np

def sigmoid(x: float) -> float:
    return 1/(1 + np.exp(-x))

def swish(x: float) -> float:
    """
    Implements the Swish activation function.

    Args:
        x: Input value

    Returns:
        The Swish activation value
    """
    # Your code here
    return x*sigmoid(x)