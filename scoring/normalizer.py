from typing import List


def min_max_normalize(values: List[float]) -> List[float]:
    min_v = min(values)
    max_v = max(values)

    if max_v - min_v < 1e-6:
        return [0.5 for _ in values]

    return [(v - min_v) / (max_v - min_v) for v in values]