from geometria.utilidades_geo import linea_simple, arco


class PistaNURDS:
    def __init__(self):

        # Dimensiones de la pista
        self.radio_exterior = 8.08
        self.radio_interior = 3.811320754716981
        self.ancho = self.radio_exterior - self.radio_interior

        # Puntos de control para la pista
        self.ext_p0 = (-5.335849056603774, -8.384905660377358)
        self.ext_p1 = ( 5.335849056603774, -7.775094339622641)
        self.ext_p2 = ( 5.335849056603774,  8.384905660377358)
        self.ext_p3 = (-5.335849056603774,  7.775094339622641)

        self.int_p0 = (-5.335849056603774, -3.811320754716981)
        self.int_p1 = ( 5.335849056603774, -3.811320754716981)
        self.int_p2 = ( 5.335849056603774,  3.811320754716981)
        self.int_p3 = (-5.335849056603774,  3.811320754716981)

        #Centro de las curvas
        self.ext_dech_centro = ( 5.335849056603774,  0.3049056603773585)
        self.ext_izda_centro = (-5.335849056603774, -0.3049056603773585)
        self.int_dech_centro = ( 5.335849056603774,  0.0)
        self.int_izda_centro = (-5.335849056603774,  0.0)
        
        # Puntos de pivote y jam
        self.pivot0 = (-5.335849056603774, 3.811320754716981)
        self.pivot1 = (-5.335849056603774, 7.775094339622641)
        self.jam0 = (3.811320754716981, 3.811320754716981)
        self.jam1 = (3.811320754716981, 8.262943396226415)

    def construir_bordes(self):
        borde_exterior = (
            linea_simple(self.ext_p0, self.ext_p1, n=140) +
            arco(self.ext_dech_centro, self.radio_exterior, self.ext_p1, self.ext_p2, antihorario=True, n=320) +
            linea_simple(self.ext_p2, self.ext_p3, n=140) +
            arco(self.ext_izda_centro, self.radio_exterior, self.ext_p3, self.ext_p0, antihorario=True, n=320)
        )

        borde_interior = (
            linea_simple(self.int_p0, self.int_p1, n=140) +
            arco(self.int_dech_centro, self.radio_interior, self.int_p1, self.int_p2, antihorario=True, n=260) +
            linea_simple(self.int_p2, self.int_p3, n=140) +
            arco(self.int_izda_centro, self.radio_interior, self.int_p3, self.int_p0, antihorario=True, n=260)
        )

        return borde_exterior, borde_interior