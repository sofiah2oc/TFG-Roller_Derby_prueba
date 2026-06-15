import math
import numpy as np


def angulo(cx, cy, x, y):
    return math.atan2(y - cy, x - cx)


def distancia(p0, p1):
    return math.hypot(p1[0] - p0[0], p1[1] - p0[1])


def punto_medio(p0, p1):
    return ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)


def linea_simple(p0, p1, n=140):
    x0, y0 = p0
    x1, y1 = p1
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    return list(zip(xs, ys))


def arco(centro, radio, punto_inicio, punto_fin, antihorario=True, n=320):
    cx, cy = centro
    sx, sy = punto_inicio
    ex, ey = punto_fin

    a0 = angulo(cx, cy, sx, sy)
    a1 = angulo(cx, cy, ex, ey)

    if antihorario:
        if a1 <= a0:
            a1 += 2 * math.pi
        angulos = np.linspace(a0, a1, n)
    else:
        if a1 >= a0:
            a1 -= 2 * math.pi
        angulos = np.linspace(a0, a1, n)

    return [
        (cx + radio * math.cos(a), cy + radio * math.sin(a))
        for a in angulos
    ]