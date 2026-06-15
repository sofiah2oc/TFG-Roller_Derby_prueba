import math

import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces
from shapely import LineString

from geometria.pistaNURDS import PistaNURDS
from geometria.frenet import LineaFrenetPista
from entorno.render_pygame import RenderizadorPista

from agentes.agente_derby import AgenteDerby

from reglas.reglas_derby import dentro_pista, limites_pista_en_s

#Entrenamiento 1, jammer da vueltas a la pista
class TrackEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode="human", window_size=(1100, 650)):
        super().__init__()
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=np.array([0.0, -5.0, 0.0, -5.0, -5.0], dtype=np.float32),
            high=np.array([1.0, 5.0, 10.0, 5.0, 5.0], dtype=np.float32),
            dtype=np.float32
        )

        self.pista = PistaNURDS()
        self.frenet = LineaFrenetPista(self.pista)
        self.borde_exterior, self.borde_interior = self.pista.construir_bordes()
        self.borde_exterior_line = LineString(self.borde_exterior)
        self.borde_interior_line = LineString(self.borde_interior)

        self.renderizador = RenderizadorPista(window_size=window_size)

        xs = [p[0] for p in self.borde_exterior]
        ys = [p[1] for p in self.borde_exterior]
        margen = 1.5
        self.mundo_x = (min(xs) - margen, max(xs) + margen)
        self.mundo_y = (min(ys) - margen, max(ys) + margen)

        self.fondo = (255, 255, 255)
        self.color_pista = (0, 90, 210)
        self.color_central = (220, 0, 0)

        self.ds = 0.1
        self.precalcular_limites_pista(ds=self.ds)

        self.max_time = 30        # segundos
        self.max_steps = int(self.max_time / 0.1)   # dt = 0.1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s0 = 0.0
        d0 = 0.0    
        self.agente = AgenteDerby(self.frenet, s0=0, d0=0)
        self.steps = 0

        s = self.agente.s
        d = self.agente.d
        
        # avance continu para saber si ha completado la vuelta
        self.s_continuo = self.agente.s
        self.s_anterior_pista = self.agente.s

        # penalizacion por salirse de la pista (tiempo)
        self.penalizacion_steps = 0
        self.fuera_pista = False
        self.d_salida = 0.0

        dmin, dmax = limites_pista_en_s(self.frenet, self.limites_pista, self.ds, s)

        obs = np.array([ s / self.frenet.longitud_pista, d,self.agente.v, dmin, dmax], dtype=np.float32)

        return obs, {}

    def step(self, action):

        # 1. PENALIZACIÓN (estado bloqueado)
        if self.fuera_pista:
            return self._step_penalizacion()

        # 2. GUARDAR ESTADO ANTERIOR
        s_prev = self.agente.s
        self.steps += 1

        # 3. APLICAR ACCIÓN
        self.agente.step(action)

        s_new = self.agente.s
        d = self.agente.d

        # 4. ACTUALIZAR s_continuo
        self._actualizar_s_continuo()

        # 5. REGLAS (salida de pista)
        if not dentro_pista(self.frenet, self.limites_pista, self.ds, s_new, d):
            return self._salida_de_pista()

        # 6. REWARD
        avance = max(0, s_new - s_prev)

        #reward = 0.1 * avance
        reward = 0
        reward -= 1

        #reward += 0.3 * (self.agente.v / self.agente.v_max)

        if self.agente.v >= 0.95* self.agente.v_max:
           reward += 0.5
        
        if self.agente.v < 0:
            reward -= 1

        # 7. EVENTOS
        terminated = False
        truncated = False

        if self.s_continuo >= self.frenet.longitud_pista:
            reward += 100
            print("Vuelta completada")
            terminated = True
            #reiniciar para seguir entrenando
            self.s_continuo = 0.0   

        if self.steps >= self.max_steps:
            print("Tiempo máximo alcanzado")
            truncated = True

        # 8. OBS
        return self._get_obs(), reward, terminated, truncated, {}
    

    def render(self):
        if self.render_mode != "human":
            return

        self.renderizador.iniciar("Pista NURDS")
        pantalla = self.renderizador.pantalla

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        pantalla.fill(self.fondo)

        self.renderizador.dibujar_polilinea(self.borde_exterior, self.color_pista, 5, self.mundo_x, self.mundo_y)
        self.renderizador.dibujar_polilinea(self.borde_interior, self.color_pista, 5, self.mundo_x, self.mundo_y)
        self.renderizador.dibujar_polilinea(self.frenet.linea_central, self.color_central, 2, self.mundo_x, self.mundo_y)

        self.renderizador.dibujar_segmento(self.pista.pivot0, self.pista.pivot1, self.color_pista, 5, self.mundo_x, self.mundo_y)
        self.renderizador.dibujar_segmento(self.pista.jam0, self.pista.jam1, self.color_pista, 5, self.mundo_x, self.mundo_y)


        if hasattr(self, "agente"):
            x, y = self.agente.posicion_xy()
            px, py = self.renderizador.mundo_a_px(
                x, y, self.mundo_x, self.mundo_y )

            pygame.draw.circle(
                self.renderizador.pantalla,
                (0,0,0),
                (px,py),
                10 )
        
        texto = self.renderizador.fuente.render(
            f"Rext={self.pista.radio_exterior:.2f}m | Rint={self.pista.radio_interior:.2f}m | L={self.frenet.longitud_pista:.2f}m",
            True,
            (20, 20, 20),
        )
        pantalla.blit(texto, (12, 10))

        pygame.display.flip()
        #tiempo
        #self.renderizador.reloj.tick(self.metadata["render_fps"])
        self.renderizador.reloj.tick(int(1 / 0.1))  # = 10 FPS


    def close(self):
        self.renderizador.cerrar()

    
    def precalcular_limites_pista(self, ds=0.1):

        self.limites_pista = []

        s = 0
        while s < self.frenet.longitud_pista:

            cx,cy = self.frenet.s_a_xy(s)
            nx,ny = self.frenet.normal_en_s(s)

            # punto muy lejos en cada dirección
            p_ext = (cx + nx*20, cy + ny*20)
            p_int = (cx - nx*20, cy - ny*20)
            
            # rayos
            linea_normal = LineString([p_int, p_ext])

            inter_ext = linea_normal.intersection(self.borde_exterior_line)
            inter_int = linea_normal.intersection(self.borde_interior_line)

            # Si hay varios puntos de intersección
            if inter_ext.geom_type == "MultiPoint":
                inter_ext = min(inter_ext.geoms, key=lambda p: math.hypot(p.x-cx, p.y-cy))

            if inter_int.geom_type == "MultiPoint":
                inter_int = min(inter_int.geoms, key=lambda p: math.hypot(p.x-cx, p.y-cy))

            d_ext = math.hypot(inter_ext.x-cx, inter_ext.y-cy)
            d_int = -math.hypot(inter_int.x-cx, inter_int.y-cy)

            self.limites_pista.append((s,d_int,d_ext))

            s += ds

   
    # Reglas de salida de pista
    def _step_penalizacion(self):
        self.penalizacion_steps -= 1

        reward = -1.0 # penalización fuera de pista

        if self.penalizacion_steps <= 0:
            self.fuera_pista = False

            dmin, dmax = limites_pista_en_s(
                self.frenet, self.limites_pista, self.ds, self.agente.s
            )
            self.agente.d = np.clip(self.d_salida, dmin + 0.1, dmax - 0.1)

        return self._get_obs(), reward, False, False, {}
    
    #Cuando detecta que se ha salido de pista
    def _salida_de_pista(self):
        reward = -50

        self.aplicar_penalizacion_fuera_pista()

        return self._get_obs(), reward, False, False, {}
    
    #determina el retroceso si se sale de pista y el tiempo de espera
    def aplicar_penalizacion_fuera_pista(self):

        # guardar d original
        self.d_salida = self.agente.d
        # Retroceder 3 metros en s
        retroceso = 3.0
        self.agente.s = (self.agente.s - retroceso) % self.frenet.longitud_pista
        # Resetear dinámica
        self.agente.v = 0.0
        self.agente.a = 0.0  

        # Activar castigo temporal
        self.penalizacion_steps = 30   # 3 segundos (dt=0.1)
        self.fuera_pista = True


    def _actualizar_s_continuo(self):
        s_pista = self.agente.s

        self.s_continuo = self.frenet.actualizar_s_continuo(
            self.s_anterior_pista,
            s_pista,
            self.s_continuo
        )

        self.s_anterior_pista = s_pista

    
    def _get_obs(self):
        s = self.agente.s
        d = self.agente.d

        dmin, dmax = limites_pista_en_s(
            self.frenet, self.limites_pista, self.ds, s
        )

        return np.array([
            s / self.frenet.longitud_pista,
            d,
            self.agente.v,
            dmin,
            dmax
        ], dtype=np.float32)