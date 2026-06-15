import math

import numpy as np
import random
import pygame
import gymnasium as gym
from gymnasium import spaces
from shapely import LineString
from stable_baselines3 import PPO

from agentes.pack import Pack
from fisica.colisiones import resolver_colision_frenet
from geometria.pistaNURDS import PistaNURDS
from geometria.frenet import LineaFrenetPista
from entorno.render_pygame import RenderizadorPista
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agentes.agente_derby import AgenteDerby

from reglas.reglas_derby import dentro_pista, limites_pista_en_s
class DummyEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(5,),   
                dtype=np.float32)
    
            self.action_space = spaces.MultiDiscrete([5, 5])

        def reset(self, seed=None, options=None):
            return np.zeros(5, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(5, dtype=np.float32), 0.0, False, False, {}
class TrackEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode="human", window_size=(1100, 650)):
        super().__init__()
        self.render_mode = render_mode

        self.action_space = spaces.MultiDiscrete([5, 5])
        self.observation_space = spaces.Box(
                low=np.array([
                    0.0, -1.0, 0.0, -1.0, -1.0, -1.0, 
                    0.0, -1.0, 0.0, -1.0, -1.0, -1.0, 
                    0.0 , -1.0, 0.0, 0.0, 
                    -1.0, -1.0
                ], dtype=np.float32),

                high=np.array([
                    1.0,  1.0, 1.0,  1.0,  1.0,  1.0, 1.0, 
                    1.0,  1.0, 1.0,  1.0,  1.0,  1.0, 1.0, 
                    1.0, 1.0, 1.0, 1.0
                ], dtype=np.float32),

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

        # modelos entrenados de jammer
        self.modelos_jammer = []

        paths = [
            "experimentos/exp_prueba_01", #exterior
            #"experimentos/exp_01_v1", #interior
        ]

        for p in paths:
            modelo, norm = self._cargar_modelo(p)
            self.modelos_jammer.append((modelo, norm, p))

        # scripts disponibles
        #self.scripts_jammer = ["recto", "zigzag", "agresivo", "interior", "exterior"]
        self.scripts_jammer = [ "zigzag", "agresivo", "interior", "exterior"]


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        self.num_salidas_bloqueadoras = 0
        self.num_expulsiones_jammer = 0
        self.num_colisiones = 0
        self.contactos_ilegales = 0
        self.contrasentidos = 0
        self.exito = False

        L = self.frenet.longitud_pista

        self.delay_jammer_steps = int(2 / 0.1)  # 2 segundos
        self.contador_delay_jammer = 0
        # =========================
        # PACK (posición aleatoria)
        # =========================
        s_pack = np.random.uniform(0, 2*L/3)
        self.pack = Pack(
            self.frenet,
            s_inicial=s_pack,
            longitud=6.0,
            velocidad=np.random.uniform(0.0, 1.0) 
        )

        # =========================
        # BLOQUEADORAS
        # =========================
        self.bloqueadoras = [
            AgenteDerby(self.frenet, tipo="bloqueadora", limites_pista=self.limites_pista, ds=self.ds),
            AgenteDerby(self.frenet, tipo="bloqueadora", limites_pista=self.limites_pista, ds=self.ds)
        ]


        # dentro o detrás del pack (0 → 1/4 vuelta)
        for b in self.bloqueadoras:
            offset_b = np.random.uniform(0, 0.25 * L)
            s_b = (s_pack - offset_b) % L

            dmin, dmax = limites_pista_en_s(
                self.frenet, self.limites_pista, self.ds, s_b
            )

            b.s = s_b
            b.d = np.random.uniform(dmin + 0.3, dmax - 0.3)
            b.v = np.random.uniform(0, 2)

        # =========================
        # JAMMER
        # =========================
        self.jammer = AgenteDerby(self.frenet, tipo="jammer", limites_pista=self.limites_pista, ds=self.ds)
        self.jammer_ha_pasado = False #indica si la jammer ha pasado el pack alguna vez, para evitar que empiece por delante
        self.estado_anterior_jammer = None
        self.ha_estado_dentro = False
        # elegir comportamiento
        self.tipo_jammer = random.choice(["modelo", "script"])

        if self.tipo_jammer == "modelo":
            self.modelo_jammer, self.norm_jammer, nombre = random.choice(self.modelos_jammer)
            print(f"🧠 Jammer: MODELO ({nombre})")
        else:
            self.script_jammer = random.choice(self.scripts_jammer)
            print(f"📜 Jammer: SCRIPT ({self.script_jammer})")
        #print(f"🎯 Jammer → {self.info_jammer}")


        # detrás de la bloqueadora (0 → 1/2 vuelta)
        offset_j = np.random.uniform(0, 0.5 * L)
        s_j = (s_b - offset_j) % L

        dmin_j, dmax_j = limites_pista_en_s(
                self.frenet, self.limites_pista, self.ds, s_j
            )
        
        self.jammer.s = s_j
        self.jammer.d = np.random.uniform(dmin_j + 0.3, dmax_j - 0.3)
        self.jammer.v = np.random.uniform(0, 2)


        #print(f"📍 Bloqueadora → s={self.bloqueadora.s:.2f}, d={self.bloqueadora.d:.2f}")
        #print(f"🎯 Jammer     → s={self.jammer.s:.2f}, d={self.jammer.d:.2f}")
        #print(f"📦 Pack → s={self.pack.s:.2f}, L={self.pack.L:.2f}")

        return self._get_obs(), {}

    def step(self, action):

        L = self.frenet.longitud_pista
        
        reward = 0
        # 1. PENALIZACIÓN (estado bloqueado)
        if self.jammer.fuera_pista:
            self.jammer.step_penalizacion(
                self.frenet, self.limites_pista, self.ds
            )
        else:
             self._step_jammer()
        
        for i, b in enumerate(self.bloqueadoras):
            if b.fuera_pista:
                reward += b.step_penalizacion(
                    self.frenet, self.limites_pista, self.ds
                )
            
            else:                
                b.step(action[i])

        # 2. GUARDAR ESTADO ANTERIOR
        self.steps += 1

        # 3. APLICAR ACCIÓN
        self.pack.actualizar(0.1)

        # 5. REGLAS (salida de pista)
        # BLOQUEADORA
        for b in self.bloqueadoras:
            if not b.fuera_pista and not dentro_pista(
                self.frenet, self.limites_pista, self.ds,
                b.s, b.d
            ):
                b.aplicar_penalizacion_fuera_pista(self.frenet)
                reward -= 50
                self.num_salidas_bloqueadoras += 1
                #print("Bloqueadora fuera de pista")


        # JAMMER
        if not self.jammer.fuera_pista and not dentro_pista(
            self.frenet, self.limites_pista, self.ds,
            self.jammer.s, self.jammer.d
        ):
            self.jammer.aplicar_penalizacion_fuera_pista(self.frenet)
            reward += 5 





        #L = self.frenet.longitud_pista
        #dist_bj = (self.jammer.s - self.b.s + L/2) % L - L/2
        colisiones = 0
        for b in self.bloqueadoras:
            evento = resolver_colision_frenet(self.jammer, b, self.frenet)
            zona_legal = self.pack.en_zona_contacto(b)

            dist_s = (self.jammer.s - b.s + L/2) % L - L/2

            if not self.jammer.fuera_pista:
                
                if dist_s > 1 and not evento["colision"]:
                   reward -= 0.5
            
                dist_d = abs(self.jammer.d - b.d)
                if dist_d > 0.3 and not evento["colision"]:
                    dmin, dmax = limites_pista_en_s(
                        self.frenet,
                        self.limites_pista,
                        self.ds,
                        b.s
                    )

                    d_range = max(abs(dmin), abs(dmax))
                    reward -= 0.5 * (dist_d / d_range)

            # COLISIONES ENTRE BLOQUEADORAS
            for i in range(len(self.bloqueadoras)):
                for j in range(i + 1, len(self.bloqueadoras)):
                    b1 = self.bloqueadoras[i]
                    b2 = self.bloqueadoras[j]

                    resolver_colision_frenet(b1, b2, self.frenet)


            if not zona_legal:
                reward -= 2.0

            if evento["colision"]:   
                self.num_colisiones += 1
                col_valida=True
                if not self.pack.en_zona_contacto(self.jammer):
                    reward -= 30   # ilegal
                    self.contactos_ilegales += 1
                    col_valida=False    
                    #print("Colisión ilegal: jammer fuera de zona de pack")

                if b.v < -0.5 and dist_s < 0:  # bloqueadora va contrasentido y está por delante → colisión contra sentido
                    reward -=30   # contra sentido
                    self.contrasentidos += 1
                    col_valida=False
                    #print("Colisión contra sentido: jammer por delante bloqueadora")

                # empujar fuera
                if not dentro_pista(self.frenet, self.limites_pista, self.ds, self.jammer.s, self.jammer.d):
                    reward += 50
                    self.num_expulsiones_jammer += 1
                    #print("Colisión empujando fuera: bloqueadora empuja jammer fuera de pista")
                
                if col_valida:
                    colisiones += 1         
                    #print("Colisión válida: jammer dentro de zona de pack y bloqueadora no va contrasentido")
        
        if colisiones > 0:
            reward += 1
        
        for b in self.bloqueadoras:
            if not b.fuera_pista and not dentro_pista(
                self.frenet, self.limites_pista, self.ds,
                b.s, b.d
            ):
                b.aplicar_penalizacion_fuera_pista(self.frenet)
                reward -= 0
                self.num_salidas_bloqueadoras += 1
                #print("Bloqueadora fuera de pista después de colisión")

        # JAMMER
        if not self.jammer.fuera_pista and not dentro_pista(
            self.frenet, self.limites_pista, self.ds,
            self.jammer.s, self.jammer.d
        ):
            self.jammer.aplicar_penalizacion_fuera_pista(self.frenet)
            reward += 50
            print("Jammer fuera de pista después de colisión")
        estado_actual = self.pack.estado_jammer(self.jammer)
        
        # detectar si ha estado dentro alguna vez
        if estado_actual == "dentro":
            self.ha_estado_dentro = True
        # solo si tenemos estado anterior
        if self.estado_anterior_jammer is not None:
            # condición: dentro → delante
            if (
                self.estado_anterior_jammer == "dentro" and
                self.ha_estado_dentro
                and estado_actual == "delante"
            ):
                self.jammer_ha_pasado = True
               # print("✅ Jammer ha pasado el pack correctamente")
            if (
                self.estado_anterior_jammer == "dentro"
                and estado_actual == "detras"
            ):
                self.jammer_ha_pasado = False
                self.ha_estado_dentro = False
                #print("Jammer ha retrocedido")

        self.estado_anterior_jammer = estado_actual
        # penalización por estar delante si no ha pasado el pack
       # if self.jammer_ha_pasado:
        #    reward -= 2
        #else:
         #   reward += 0.1

        # 7. EVENTOS
        terminated = False
        truncated = False


        if self.jammer_ha_pasado and not self.pack.en_zona_contacto(self.jammer):
            reward -= 100 
            truncated = True
            print("Jammer gana")

        if self.steps >= self.max_steps:
            reward += 100
            self.exito = True
            print("Tiempo máximo alcanzado")
            terminated = True

        # 8. OBS
        info = {}

        if terminated or truncated:
            info = {
                "exito": self.exito,
                "salidas_bloqueadoras": self.num_salidas_bloqueadoras,
                "expulsiones_jammer": self.num_expulsiones_jammer,
                "colisiones": self.num_colisiones,
                "contactos_ilegales": self.contactos_ilegales,
                "contrasentidos": self.contrasentidos,
            }

        return self._get_obs(), reward, terminated, truncated, info
    
   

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

        # PISTA
        self.renderizador.dibujar_polilinea(self.borde_exterior, self.color_pista, 5, self.mundo_x, self.mundo_y)
        self.renderizador.dibujar_polilinea(self.borde_interior, self.color_pista, 5, self.mundo_x, self.mundo_y)
        self.renderizador.dibujar_polilinea(self.frenet.linea_central, self.color_central, 2, self.mundo_x, self.mundo_y)

        self.renderizador.dibujar_segmento(self.pista.pivot0, self.pista.pivot1, self.color_pista, 5, self.mundo_x, self.mundo_y)
        self.renderizador.dibujar_segmento(self.pista.jam0, self.pista.jam1, self.color_pista, 5, self.mundo_x, self.mundo_y)

        # ESCALA
        escala = self.renderizador.W / (self.mundo_x[1] - self.mundo_x[0])

        # BLOQUEADORAS (negro)
        radio_px = int(self.bloqueadoras[0].radio * escala)
        for b in self.bloqueadoras:
            xb, yb = b.posicion_xy()
            px, py = self.renderizador.mundo_a_px(xb, yb, self.mundo_x, self.mundo_y)
            pygame.draw.circle(pantalla, (0,0,0), (px, py), radio_px)

        # JAMMER (rojo)
        xj, yj = self.jammer.posicion_xy()
        px_j, py_j = self.renderizador.mundo_a_px(xj, yj, self.mundo_x, self.mundo_y)

        pygame.draw.circle(
            pantalla,
            (255, 50, 50),
            (px_j, py_j),
            radio_px
        )

        # PACK
        s_pack = self.pack.s
        L_pack = self.pack.L

        s1 = (s_pack - L_pack / 2) % self.frenet.longitud_pista
        s2 = (s_pack + L_pack / 2) % self.frenet.longitud_pista

        # color dinámico
        if not self.pack.en_zona_contacto(self.jammer):
            color_pack = (255, 150, 150)  # rojo suave
        else:
            color_pack = (150, 220, 255)  # azul clarito

        num_points = 30
        points = []

        if s1 <= s2:
            s_vals = np.linspace(s1, s2, num_points)
        else:
            # el pack cruza el origen → dividir en dos tramos
            s_vals_1 = np.linspace(s1, self.frenet.longitud_pista, num_points // 2)
            s_vals_2 = np.linspace(0, s2, num_points // 2)
            s_vals = np.concatenate([s_vals_1, s_vals_2])

        for s in s_vals:
            x, y = self.frenet.s_a_xy(s % self.frenet.longitud_pista)
            px, py = self.renderizador.mundo_a_px(x, y, self.mundo_x, self.mundo_y)
            points.append((px, py))

        pygame.draw.lines(
            pantalla,
            color_pack,
            False,
            points,
            6
        )

        # TEXTO
        texto = self.renderizador.fuente.render(
            f"Rext={self.pista.radio_exterior:.2f}m | Rint={self.pista.radio_interior:.2f}m | L={self.frenet.longitud_pista:.2f}m",
            True,
            (20, 20, 20),
        )
        pantalla.blit(texto, (12, 10))

        pygame.display.flip()

        # FPS
        self.renderizador.reloj.tick(int(1 / 0.1))  # 10 FPS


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

  



    def _actualizar_s_continuo(self):
        s_pista = self.bloqueadora.s

        self.s_continuo = self.frenet.actualizar_s_continuo(
            self.s_anterior_pista,
            s_pista,
            self.s_continuo
        )

        self.s_anterior_pista = s_pista

    
    def _get_obs(self):

        L = self.frenet.longitud_pista
        obs = []

        for b in self.bloqueadoras:

            s_b = b.s
            d_b = b.d
            v_b = b.v

            # =========================
            # JAMMER RELATIVA
            # =========================
            dist_s_j = (self.jammer.s - s_b) % L
            if dist_s_j > L / 2:
                dist_s_j -= L

            dist_d_j = self.jammer.d - d_b

            # =========================
            # PACK RELATIVO
            # =========================
            dist_s_pack = (self.pack.s - s_b) % L
            if dist_s_pack > L / 2:
                dist_s_pack -= L

            # =========================
            # CONCATENAR
            # =========================
            dmin, dmax = limites_pista_en_s(
                self.frenet, self.limites_pista, self.ds, s_b
            )
            d_range = max(abs(dmin), abs(dmax))
            #normalizacion
            obs.extend([
                s_b / L,               #
                d_b/2.5,              
                v_b / 7.0,             # v_max
                dist_s_j / (L/2),      #
                dist_d_j/5.0,       
                dist_s_pack / (L/2)
            ])

        #jammer en zona legal
        zona_legal = 1.0 if self.pack.en_zona_contacto(self.jammer) else 0.0

        #jammer global
      
        obs.extend([
            self.jammer.s / L,
            self.jammer.d/2.5, #/ d_range_j,
            self.jammer.v / 7.0,
            zona_legal
        ])

        # distancia entre bloqueadoras
        b1, b2 = self.bloqueadoras
 
        dist_s_bb = (b2.s - b1.s + L/2) % L - L/2
        dist_d_bb = b2.d - b1.d

        obs.extend([
            dist_s_bb / (L/2),
            dist_d_bb / 5.0
        ])
   
        return np.array(obs, dtype=np.float32)
    
    
    

    def _obs_jammer(self):

        s = self.jammer.s
        d = self.jammer.d

        dmin, dmax = limites_pista_en_s(
            self.frenet,
            self.limites_pista,
            self.ds,
            s
        )

        return np.array([
            s / self.frenet.longitud_pista,
            d,
            self.jammer.v,
            dmin,
            dmax
        ], dtype=np.float32)
    
    def _step_jammer(self):

            # mientras dure el delay → no se mueve
        if self.contador_delay_jammer < self.delay_jammer_steps:
            self.contador_delay_jammer += 1
            #return
        if self.tipo_jammer == "modelo":

            obs = self._obs_jammer()
            obs_norm = self.norm_jammer.normalize_obs(obs)
            action, _ = self.modelo_jammer.predict(obs_norm, deterministic=True)
            self.jammer.step(action)

        else:
            self.jammer.step_script(self.script_jammer) 


    def _cargar_modelo(self, path):

        def make_env():
            return DummyEnv()

        env_dummy = DummyVecEnv([make_env])

        env_norm = VecNormalize.load(
            path + "/vecnormalize.pkl",
            env_dummy
        )

        env_norm.training = False
        env_norm.norm_reward = False

        modelo = PPO.load(path + "/modelo")

        return modelo, env_norm
    
