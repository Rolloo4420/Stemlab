"""librosa's inner loops, which numba compiles on the desktop, written as array code: without numba they run as plain
Python, several seconds per song. Same results (web/test/fastlib_check.py compares them with the compiled ones)."""
from __future__ import annotations

import numpy as np


def _localmax(x, y):
    y[...] = False
    y[..., 1:-1] = (x[..., 1:-1] > x[..., :-2]) & (x[..., 1:-1] >= x[..., 2:])


def _localmin(x, y):
    y[...] = False
    y[..., 1:-1] = (x[..., 1:-1] < x[..., :-2]) & (x[..., 1:-1] <= x[..., 2:])


def _peak_pick_one(x, pre_max, post_max, pre_avg, post_avg, delta, wait, peaks):
    n = x.shape[0]
    peaks[:] = False
    delta = np.float32(delta)
    peaks[0] = x[0] >= np.max(x[: min(post_max, n)]) and x[0] >= np.mean(x[: min(post_avg, n)]) + delta
    at = wait + 1 if peaks[0] else 1
    # the largest value of x[i - pre_max : i + post_max] for every i
    padded = np.concatenate([np.full(pre_max, -np.inf, x.dtype), x, np.full(max(0, post_max - 1), -np.inf, x.dtype)])
    top = np.lib.stride_tricks.sliding_window_view(padded, pre_max + post_max)[:n].max(axis=1)
    for i in np.flatnonzero(x == top):
        if i >= at and x[i] >= np.mean(x[max(0, i - pre_avg): min(i + post_avg, n)]) + delta:
            peaks[i] = True
            at = i + wait + 1


def _peak_pick_greedy(x, pre_max, post_max, pre_avg, post_avg, delta, wait, out=None):
    x = np.asarray(x)
    if out is None:
        out = np.empty(x.shape, bool)
    for i in np.ndindex(x.shape[:-1]):
        _peak_pick_one(x[i], int(pre_max), int(post_max), int(pre_avg), int(post_avg), delta, int(wait), out[i])
    return out


def _viterbi(log_prob, log_trans, log_p_init, log_trans_threshold):
    steps, states = log_prob.shape
    value = np.zeros((steps, states), np.float64)
    ptr = np.zeros((steps, states), np.int32)
    value[0] = log_prob[0] + log_p_init
    trans = np.asarray(log_trans)
    if np.isfinite(log_trans_threshold):
        allowed = trans >= log_trans_threshold
        if not allowed.any(axis=0).all():
            raise ValueError("Empty transition matrix in Viterbi")
        trans = np.where(allowed, trans, -np.inf)
    every = np.arange(states)
    for t in range(1, steps):
        cost = value[t - 1][:, None] + trans
        ptr[t] = np.argmax(cost, axis=0)
        value[t] = log_prob[t] + cost[ptr[t], every]
    state = np.zeros(steps, np.int32)
    state[-1] = np.argmax(value[-1])
    for t in range(steps - 2, -1, -1):
        state[t] = ptr[t + 1, state[t + 1]]
    return state, value[-1:, state[-1]]


def _beat_dp(original):
    def run(localscore, frames_per_beat, tightness, *out):
        fpb = np.asarray(frames_per_beat)
        if out or np.ndim(localscore) != 1 or fpb.size != 1:
            return original(localscore, frames_per_beat, tightness, *out)
        real = np.result_type(np.asarray(localscore).dtype, fpb.dtype, np.float32).type    # the compiled signature used
        score = np.asarray(localscore, real)
        n, one = score.shape[0], real(fpb.reshape(-1)[0])
        cum = np.zeros(n, real)
        link = np.zeros(n, np.int32)
        near, far = int(round(float(one) / 2)), int(np.ceil(2 * float(one)))  # predecessors i - near ... i - far
        back = np.arange(near, far + 1, dtype=np.int64)
        with np.errstate(divide="ignore"):
            penalty = np.float64(np.float32(tightness)) * (np.log(back.astype(np.float64)) - np.float64(np.log(one))) ** 2
        threshold, first = 0.01 * score.max(), True
        for i in range(n):
            lowest = max(0, int(i - 2 * float(one) - 1) + 1)              # (int() cuts towards zero, as compiled)
            k = i - near - lowest + 1
            best, where = -np.inf, -1
            if k > 0:
                c = cum[i - near - k + 1: i - near + 1][::-1].astype(np.float64) - penalty[:k]
                j = int(np.argmax(c))
                if c[j] > best:
                    best, where = c[j], i - near - j
            cum[i] = np.float64(score[i]) + best if where >= 0 else score[i]
            if first and score[i] < threshold:
                link[i] = -1
            else:
                link[i], first = where, False
        return link, cum
    return run


def install():
    import librosa.beat
    import librosa.sequence
    import librosa.util.utils as u
    u._localmax, u._localmin = _localmax, _localmin
    setattr(u, "__peak_pick_greedy", _peak_pick_greedy)
    librosa.sequence._viterbi = _viterbi
    setattr(librosa.beat, "__beat_track_dp", _beat_dp(getattr(librosa.beat, "__beat_track_dp")))
