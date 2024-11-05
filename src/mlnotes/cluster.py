"""k-means clustering with k-means++ seeding, written with plain lists."""

from __future__ import annotations

import random
from typing import Sequence

__all__ = ["KMeans", "kmeans_plus_plus", "squared_distance", "elbow"]


