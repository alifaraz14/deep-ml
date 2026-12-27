import math
import numpy as np

def sigmoid(x):
    return 1/(1 + np.exp(-x))

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Your code here
    features = np.array(features)
    labels = np.array(labels)
    weights = np.array(weights)
    probabilities = sigmoid(features @ weights + bias)
    mse = np.mean((labels - probabilities)**2)
    return np.round(probabilities,4).tolist(), round(mse, 4)