"""Logistic regression: sigmoid, log loss, training and thresholding."""

from __future__ import annotations

import math
import unittest

from mlnotes.logistic import EPSILON, LogisticRegression, log_loss, sigmoid
from mlnotes.metrics import roc_auc
from mlnotes.preprocess import StandardScaler


