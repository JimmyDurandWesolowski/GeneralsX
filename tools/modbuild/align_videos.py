#!/usr/bin/env python3
"""Find the time offset between two recordings of the same scripted scene (e.g. the main menu
3D scene recorded from two game instances that finished loading at different times).

Frames are reduced to small zero-mean grey images, so brightness differences between the two
versions (mods vs stock) do not matter; the offset maximising the mean frame correlation wins.
Prints the offset in seconds: positive means B lags A (trim that much from the start of B).

    align_videos.py A.mkv B.mkv [--max 15] [--fps 10]
"""
import argparse
import subprocess

import numpy as np

W, H = 64, 40


def frames(path, fps):
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', path, '-vf',
                          f'fps={fps},scale={W}:{H},format=gray', '-f', 'rawvideo', '-'],
                         check=True, capture_output=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
    f = f[:, 4:-4, 4:W * 2 // 3]                 # skip the menu buttons on the right and the borders
    f = f.reshape(len(f), -1)
    f -= f.mean(1, keepdims=True)
    n = np.linalg.norm(f, axis=1, keepdims=True)
    return f / np.maximum(n, 1e-6), n[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--max', type=float, default=15.0)
    ap.add_argument('--fps', type=float, default=10.0)
    a = ap.parse_args()
    fa, na = frames(a.a, a.fps)
    fb, nb = frames(a.b, a.fps)
    # ignore black loading frames
    live_a, live_b = na > 0.2 * na.max(), nb > 0.2 * nb.max()
    best = (-2.0, 0)
    lim = int(a.max * a.fps)
    for k in range(-lim, lim + 1):           # B[i + k] ~ A[i]
        i0, i1 = max(0, -k), min(len(fa), len(fb) - k)
        if i1 - i0 < a.fps * 10:
            continue
        m = live_a[i0:i1] & live_b[i0 + k:i1 + k]
        if m.sum() < a.fps * 10:
            continue
        s = float(np.mean(np.sum(fa[i0:i1][m] * fb[i0 + k:i1 + k][m], 1)))
        if s > best[0]:
            best = (s, k)
    print(f'{best[1] / a.fps:.2f} {best[0]:.3f}')


if __name__ == '__main__':
    main()
