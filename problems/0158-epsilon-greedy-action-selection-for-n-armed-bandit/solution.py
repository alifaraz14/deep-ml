import numpy as np
import random

def epsilon_greedy(Q, epsilon=0.1):
    """
    Selects an action using epsilon-greedy policy.
    Q: np.ndarray of shape (n,) -- estimated action values
    epsilon: float in [0, 1]
    Returns: int, selected action index
    """
    # Your code here
    number = np.random.random()
    if (number >= epsilon):
        return np.argmax(Q)
    else:
        return np.random.randint(0,len(Q))
