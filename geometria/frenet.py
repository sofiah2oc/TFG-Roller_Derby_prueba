import math
from shapely.geometry import LineString, Point
from geometria.utilidades_geo import punto_medio, linea_simple, arco


class LineaFrenetPista:
    def __init__(self, pista, n_recta=140, n_arco=320):
        self.pista = pista
        self.n_recta = n_recta
        self.n_arco = n_arco

        self.linea_central = []
        self.linea_shapely = None
        self.longitud_pista = 0.0

        self.limites_pista = []

        self.construir_linea_central()

    def construir_linea_central(self):
        p = self.pista

        # Puntos centrales entre los bordes exterior e interior
        self.c_p0 = punto_medio(p.ext_p0, p.int_p0)
        self.c_p1 = punto_medio(p.ext_p1, p.int_p1)
        self.c_p2 = punto_medio(p.ext_p2, p.int_p2)
        self.c_p3 = punto_medio(p.ext_p3, p.int_p3)
        # Centros de los arcos centrales
        self.centro_central_dcha = punto_medio(p.ext_dech_centro, p.int_dech_centro)
        self.centro_central_izda = punto_medio(p.ext_izda_centro, p.int_izda_centro)
        self.radio_central = 0.5 * (p.radio_exterior + p.radio_interior)
        # Construcción de la línea central usando segmentos rectos y arcos
        recta_superior = linea_simple(self.c_p2, self.c_p3, n=self.n_recta)
        arco_izquierdo = arco(self.centro_central_izda, self.radio_central, self.c_p3, self.c_p0, antihorario=True, n=self.n_arco)
        recta_inferior = linea_simple(self.c_p0, self.c_p1, n=self.n_recta)
        arco_derecho = arco(self.centro_central_dcha, self.radio_central, self.c_p1, self.c_p2, antihorario=True, n=self.n_arco)

        self.linea_central = recta_superior + arco_izquierdo[1:] + recta_inferior[1:] + arco_derecho[1:]

        if self.linea_central[0] != self.linea_central[-1]:
            self.linea_central.append(self.linea_central[0])
        # Construcción de la línea central como objeto Shapely para facilitar cálculos de proyección y longitud
        self.linea_shapely = LineString(self.linea_central)
        self.longitud_pista = self.linea_shapely.length

        # calcular límites de cada tramo en s
        self.s_tramos = {}

        s_acum = 0.0

        # longitudes aproximadas de cada tramo
        recta_sup_len = LineString(recta_superior).length
        arco_izq_len = LineString(arco_izquierdo).length
        recta_inf_len = LineString(recta_inferior).length
        arco_der_len = LineString(arco_derecho).length

        # guardar rangos
        self.s_tramos["recta_sup"] = (s_acum, s_acum + recta_sup_len)
        s_acum += recta_sup_len

        self.s_tramos["curva_izq"] = (s_acum, s_acum + arco_izq_len)
        s_acum += arco_izq_len

        self.s_tramos["recta_inf"] = (s_acum, s_acum + recta_inf_len)
        s_acum += recta_inf_len

        self.s_tramos["curva_der"] = (s_acum, s_acum + arco_der_len)
        s_acum += arco_der_len


    def en_curva(self, s):
        s = self.envolver_s(s)

        s0, s1 = self.s_tramos["curva_izq"]
        if s0 <= s < s1:
            return True

        s0, s1 = self.s_tramos["curva_der"]
        if s0 <= s < s1:
            return True

        return False
    
    
    def envolver_s(self, s):
        return s % self.longitud_pista

# Funciones de conversión entre coordenadas cartesianas (x, y) y coordenadas de pista (s, d)
    def xy_a_s(self, x, y):
        return self.envolver_s(self.linea_shapely.project(Point(x, y)))

    def s_a_xy(self, s):
        p = self.linea_shapely.interpolate(self.envolver_s(s))
        return float(p.x), float(p.y)
    
    def tangente_en_s(self, s, eps=1e-3):
        x0, y0 = self.s_a_xy(s)
        x1, y1 = self.s_a_xy(s + eps)
        tx, ty = x1 - x0, y1 - y0
        norma = math.hypot(tx, ty)
        if norma < 1e-12:
            return 1.0, 0.0
        return tx / norma, ty / norma

    def normal_en_s(self, s, eps=1e-3):
        tx, ty = self.tangente_en_s(s, eps=eps)
        return ty, -tx 
        #return -ty, tx

    def xy_a_sd(self, x, y):
        s = self.xy_a_s(x, y)
        cx, cy = self.s_a_xy(s)
        nx, ny = self.normal_en_s(s)
        d = (x - cx) * nx + (y - cy) * ny
        return s, d

    def sd_a_xy(self, s, d):
        cx, cy = self.s_a_xy(s)
        nx, ny = self.normal_en_s(s)
        return cx + d * nx, cy + d * ny
    
    # Función para actualizar la coordenada s de forma continua, evitando saltos bruscos al cruzar el punto de inicio/final de la pista
    def actualizar_s_continuo(self, s_anterior_pista, s_actual_pista, s_continuo_anterior):
        delta = s_actual_pista - s_anterior_pista
        if delta > self.longitud_pista / 2:
            delta -= self.longitud_pista
        elif delta < -self.longitud_pista / 2:
            delta += self.longitud_pista
        return s_continuo_anterior + delta