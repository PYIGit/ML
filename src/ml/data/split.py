"""학습용, 검증용, 최종 평가용으로 나누는 계산 (4-5 문서).

덩어리는 번호로 돌려준다: 0, 1, 2, ... (fractions의 순서).
"""
import numpy as np


def time_split(times: np.ndarray, fractions: list[float]) -> np.ndarray:
    """시각이 이른 순서로 세워 fractions의 비율대로 자른다. 시각이 같은 행은 같은 덩어리에 넣는다.

    경계의 시각과 같은 행은 모두 뒤쪽 덩어리로 간다. 그래서 비율은 정확히 맞지 않을 수 있다.
    times에 NaN이 있으면 안 된다.
    """
    times = np.asarray(times, dtype=np.float64)
    if np.isnan(times).any():
        raise ValueError("시각이 없는 행이 있다")
    n = len(times)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    srt = np.sort(times)
    cum = np.cumsum(fractions)[:-1]
    cuts = np.array([srt[min(n - 1, int(round(n * c)))] for c in cum])
    return np.searchsorted(cuts, times, side="right").astype(np.int64)


def group_random_split(groups: np.ndarray, fractions: list[float], seed: int) -> np.ndarray:
    """무작위로 나누되, 묶음 번호가 같은 행은 같은 덩어리에 넣는다. 묶음 번호가 음수인 행은 혼자 움직인다."""
    groups = np.asarray(groups, dtype=np.int64)
    n = len(groups)
    unit = groups.copy()
    alone = groups < 0
    unit[alone] = -1 - np.arange(int(alone.sum()))  # 행마다 다른 음수
    _, inv = np.unique(unit, return_inverse=True)
    u = np.random.default_rng(seed).random(int(inv.max()) + 1 if n else 0)
    cum = np.cumsum(fractions)[:-1]
    return np.searchsorted(cum, u[inv], side="right").astype(np.int64)


def count_groups_across(groups: np.ndarray, split: np.ndarray) -> int:
    """두 덩어리 이상에 걸친 묶음의 수. 묶음 번호가 음수인 행은 세지 않는다."""
    groups = np.asarray(groups, dtype=np.int64)
    split = np.asarray(split, dtype=np.int64)
    ok = groups >= 0
    if not ok.any():
        return 0
    g, s = groups[ok], split[ok]
    n_g = int(g.max()) + 1
    lo = np.full(n_g, np.iinfo(np.int64).max)
    hi = np.full(n_g, -1)
    np.minimum.at(lo, g, s)
    np.maximum.at(hi, g, s)
    return int(((hi >= 0) & (lo != hi)).sum())
