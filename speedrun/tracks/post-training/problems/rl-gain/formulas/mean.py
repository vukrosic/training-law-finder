"""Baseline: predict the mean of the training rows."""
import numpy as np

CONSTANTS = 1


def fit(rows, y):
    return float(np.mean(y))


def predict(params, row):
    return params
