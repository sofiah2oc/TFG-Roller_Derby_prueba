import numpy as np
from reglas.reglas_derby import dentro_pista, limites_pista_en_s

class AgenteDerby:

    def __init__(self, frenet, s0=0.0, d0=0.0, tipo="", limites_pista=None, ds=0.1):

        self.frenet = frenet
        # estado Frenet
        self.s = s0
        self.d = d0
        self.tipo = tipo
        # dinamica
        self.v = 0.0
        self.a = 0.0
        # parametros fisicos
        self.dt = 0.1
        self.a_max = 3.0
        self.v_max = 7.0
        #coeficiente de friccion para simular perdida de velocidad
        self.k_friccion = 0.4 
        # crecimiento aceleracion
        self.a_growth = 6.0
        # movimiento lateral
        self.delta_d = 0.15
        #tamaño
        self.radio = 0.3 # metros

        # fatiga ∈ [0,1]
        self.fatiga = 0.0  

        # parámetros
        self.recuperacion = 0.01
        self.fatiga_por_colision = 0.05

        self.track_length = frenet.longitud_pista

        # estado de penalización por salida de pista
        self.fuera_pista = False
        self.penalizacion_steps = 0
        self.d_salida = 0.0

        self.limites_pista = limites_pista
        self.ds = ds
        self.accion_actual = None # para c6

    def aplicar_accion(self, action):

        self.accion_actual = action #para c6

        if action == 0:  # acelerar
            self.a += self.a_growth * self.dt

        elif action == 1:  # frenar
            self.a -= self.a_growth * self.dt

        elif action == 2:  # izquierda
            self.d -= self.delta_d

        elif action == 3:  # derecha
            self.d += self.delta_d

        elif action == 4:  # mantener aceleracion
            pass

        # limitar aceleracion
        self.a = np.clip(self.a, -self.a_max, self.a_max)

    # -------------------------------------

    def actualizar_dinamica(self):

        # actualizar velocidadcon friccion
        self.v += (self.a - self.k_friccion * self.v) * self.dt
        #limita velocidad
        #antes   self.v = np.clip(self.v, 0, self.v_max)
        self.v = np.clip(self.v, -self.v_max, self.v_max)

        # avanzar sobre la pista
        #self.s += self.v * self.dt
        # corregir avance en curvas
        if self.frenet.en_curva(self.s):
            R = self.frenet.radio_central
            factor = np.clip(R / (R + self.d), 0.7, 1.3)
        else:
            factor = 1.0

        self.s += self.v * self.dt * factor

        self.s = self.frenet.envolver_s(self.s)
        # recuperación de fatiga
        self.fatiga -= self.recuperacion * self.dt
        self.fatiga = np.clip(self.fatiga, 0, 1)

    # -------------------------------------

    def step(self, action):
        self.aplicar_accion(action)
        self.actualizar_dinamica()

    # -------------------------------------

    def posicion_xy(self):
        return self.frenet.sd_a_xy(self.s, self.d)

    # -------------------------------------

    def observacion(self):
        return np.array([self.s, self.d, self.v], dtype=np.float32)
    

    def step_script(self, tipo_script):

        # límites
        dmin, dmax = limites_pista_en_s(
            self.frenet,
            self.limites_pista,
            self.ds,
            self.s
        )

        if tipo_script == "recto":
            self.v = min(self.v + 0.1, self.v_max)
            self.d *= 0.95

        elif tipo_script == "zigzag":
            self.v = min(self.v + 0.1, self.v_max)
            self.d += 0.2 * np.sin(self.s)

        elif tipo_script == "agresivo":
            self.v = min(self.v + 0.2, self.v_max)
            self.d += np.random.uniform(-0.3, 0.3)

        elif tipo_script == "interior":
            self.v = min(self.v + 0.2, self.v_max)
            self.d -= 0.1

        elif tipo_script == "exterior":
            self.v = min(self.v + 0.2, self.v_max)
            self.d += 0.1
        
        elif tipo_script == "quieto":
            # no cambiar nada
            self.v = 0.0
            self.a = 0.0  # por si acaso usas aceleración en otro lado
            return


        margen = 0.2
        # detectar si está pegado a borde interior
        if self.d < dmin + margen:
            self.d += 0.2 

        # detectar si está pegado a borde exterior
        elif self.d > dmax - margen:
            self.d -= 0.2 

        # seguridad final (evitar salir)
        self.d = np.clip(self.d, dmin + margen, dmax - margen)
        # actualizar posición
        self.s = (self.s + self.v * self.dt) % self.track_length

    #determina el retroceso si se sale de pista y el tiempo de espera
    def aplicar_penalizacion_fuera_pista(self, frenet):

        self.d_salida = self.d

        # retroceso
        self.s = (self.s - 3.0) % frenet.longitud_pista

        # parar agente
        self.v = 0.0
        self.a = 0.0

        self.penalizacion_steps = 30
        self.fuera_pista = True

    # Reglas de salida de pista
    def step_penalizacion(self, frenet, limites_pista, ds):

        self.penalizacion_steps -= 1

        # bloqueado
        self.v = 0.0

        if self.penalizacion_steps <= 0:
            self.fuera_pista = False

            dmin, dmax = limites_pista_en_s(
                frenet, limites_pista, ds, self.s
            )
            self.d = np.clip(self.d_salida, dmin + 0.1, dmax - 0.1)

        return -10.0