"""Значки на плане застройщика. Пока — варочная панель: четыре конфорки квадратом 2×2.

Плита на маркетинговом плане стоит там, где застройщик задумал кухню, — у вентканала.
Отсюда две подсказки: примерное место вентканала (для вытяжки) и тип комнаты «кухня».
Поиск без обучения: круги Хафа в диапазоне радиусов от толщины стены t, затем четвёрки
кругов одного радиуса, чьи центры образуют почти квадрат со стороной 2–6 радиусов.
На стиле A (чёрные стены) находит плиту на 15 планах из 16, на стиле B — на 4 из 14.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np


def find_hobs(img: np.ndarray, t: float) -> list[tuple[float, float, float]]:
    """Центры варочных панелей (x, y, радиус конфорки) в пикселях."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rmin, rmax = max(3, int(0.2 * t)), max(6, int(0.8 * t))
    circles = cv2.HoughCircles(cv2.GaussianBlur(gray, (3, 3), 0), cv2.HOUGH_GRADIENT, dp=1,
                               minDist=max(4, int(1.2 * rmin)), param1=120, param2=14,
                               minRadius=rmin, maxRadius=rmax)
    if circles is None:
        return []
    c = circles[0]
    found, seen = [], set()
    for i in range(len(c)):
        xi, yi, ri = c[i]
        near = [j for j in range(len(c)) if j != i and abs(c[j][2] - ri) <= 0.35 * ri
                and 1.8 * ri <= np.hypot(c[j][0] - xi, c[j][1] - yi) <= 7.5 * ri]
        for a, b, d in itertools.combinations(near, 3):
            key = tuple(sorted((i, a, b, d)))
            if key in seen:
                continue
            seen.add(key)
            pts = np.array([[xi, yi], c[a][:2], c[b][:2], c[d][:2]])
            xs, ys = np.sort(pts[:, 0]), np.sort(pts[:, 1])
            w = (xs[2] + xs[3] - xs[0] - xs[1]) / 2
            h = (ys[2] + ys[3] - ys[0] - ys[1]) / 2
            if not (2 * ri <= w <= 6 * ri and 2 * ri <= h <= 6 * ri and 0.6 <= w / h <= 1.67):
                continue
            tol = 0.5 * ri  # сетка 2×2: центры попарно на одной вертикали и горизонтали
            if max(xs[1] - xs[0], xs[3] - xs[2], ys[1] - ys[0], ys[3] - ys[2]) > tol:
                continue
            found.append((float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(ri)))
    out: list[tuple[float, float, float]] = []
    for f in found:
        if all(np.hypot(f[0] - o[0], f[1] - o[1]) > 3 * f[2] for o in out):
            out.append(f)
    return out
