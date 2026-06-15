import sys
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from stable_baselines3 import PPO
from entorno.track_env import TrackEnv
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


#para calcular la trayectoria
def guardar_trayectoria(env, trayectoria, nombre="trayectoria_jammer.png"):

    borde_ext = env.envs[0].borde_exterior
    borde_int = env.envs[0].borde_interior
    linea = env.envs[0].frenet.linea_central    

    ext_x = [p[0] for p in borde_ext]
    ext_y = [p[1] for p in borde_ext]

    int_x = [p[0] for p in borde_int]
    int_y = [p[1] for p in borde_int]

    tray_x = [p[0] for p in trayectoria]
    tray_y = [p[1] for p in trayectoria]
    
    cx = [p[0] for p in linea]
    cy = [p[1] for p in linea]

    plt.figure(figsize=(8, 5))

    plt.plot(ext_x, ext_y, label="Borde exterior")
    plt.plot(int_x, int_y, label="Borde interior")
    plt.plot(cx, cy, "--", linewidth=1, label="Línea central")

    plt.plot(
        tray_x,
        tray_y,
        linewidth=2,
        label="Trayectoria aprendida"
    )

    plt.axis("equal")
    plt.legend()
    plt.tight_layout()

    plt.savefig(nombre, dpi=300)
    plt.close()

    print(f"Imagen guardada en: {nombre}")
#Test para entrenamiento de una jammer
# =========================
# CONFIG
# =========================

EXP = "exp_02"
USAR_NORMALIZACION = True
def make_env():
    return TrackEnv(render_mode="human")

def main():

    env = DummyVecEnv([make_env])

    # =========================
    # NORMALIZACIÓN (opcional)
    # =========================
    if USAR_NORMALIZACION:
        print("🟢 Usando normalización")
        env = VecNormalize.load(f"experimentos/{EXP}/vecnormalize.pkl", env)
        env.training = False
        env.norm_reward = False
    else:
        print("🔴 Sin normalización")

    # =========================
    # CARGAR MODELO
    # =========================
    model = PPO.load(f"experimentos/{EXP}/modelo")

    obs = env.reset()

    # =========================
    # MÉTRICAS
    # =========================
    distancia_total = 0.0
    suma_velocidad = 0.0
    suma_velocidad_recta = 0.0
    reward_total = 0.0
    steps = 0
    steps_recta = 0
    v_max_alcanzada = 0.0
    steps_curva_izq = 0
    steps_curva_der = 0

    longitud_pista = env.envs[0].frenet.longitud_pista
    vuelta_completada = False
    trayectoria = []

    try:
        while True:

            action, _ = model.predict(obs, deterministic=True)

            # estado anterior
            s_prev = env.envs[0].agente.s

            obs, reward, done, info = env.step(action)

            agente = env.envs[0].agente
            s_new = agente.s
            v = agente.v

            #para calcular la trayectoria
            x, y = agente.posicion_xy()
            trayectoria.append((x, y))

            # avance real
            avance = (s_new - s_prev) % longitud_pista

            #caluclar tiempo en curvas
            frenet = env.envs[0].frenet
            s_env = frenet.envolver_s(s_new)

            s0_izq, s1_izq = frenet.s_tramos["curva_izq"]
            s0_der, s1_der = frenet.s_tramos["curva_der"]
            

            en_curva = False

            if s0_izq <= s_env < s1_izq:
                steps_curva_izq += 1
                en_curva = True

            elif s0_der <= s_env < s1_der:
                steps_curva_der += 1
                en_curva = True

            # acumular métricas
            distancia_total += avance
            if not en_curva:
                suma_velocidad_recta += v
                steps_recta+= 1
            suma_velocidad += v
            steps += 1
            reward_total += reward[0]
            v_max_alcanzada = max(v_max_alcanzada, v)

            # detectar vuelta
            if not vuelta_completada and distancia_total >= longitud_pista:
                tiempo = steps * 0.1
                v_media = suma_velocidad / steps
                v_media_recta = suma_velocidad_recta / steps_recta if steps_recta > 0 else 0.0

                print("\n🏁 VUELTA COMPLETADA")
                print(f"⏱️ Tiempo: {tiempo:.2f} s")
                print(f"📏 Distancia: {distancia_total:.2f} m")
                print(f"🏆 Reward total: {reward_total:.2f}")
                print(f"⚡ Velocidad media (total): {v_media:.2f} m/s")
                print(f"🛣️ Velocidad media (rectas): {v_media_recta:.2f} m/s")
                print(f"🚀 Velocidad máxima: {v_max_alcanzada:.2f} m/s\n")
               
                tiempo_curva_izq = steps_curva_izq * 0.1
                tiempo_curva_der = steps_curva_der * 0.1

                print("\n📊 TIEMPO EN CURVAS")
                print(f"⏱️ Curva izquierda: {tiempo_curva_izq:.2f} s")
                print(f"⏱️ Curva derecha: {tiempo_curva_der:.2f} s")

                guardar_trayectoria( env,trayectoria[:-1], f"experimentos/{EXP}/trayectoria_jammer.png")

                vuelta_completada = True

            env.render()

            if done:
                print("terminado por done=True")
               
                # reset métricas
                distancia_total = 0.0
                suma_velocidad = 0.0
                suma_velocidad_recta = 0.0
                reward_total = 0.0
                steps = 0
                steps_recta = 0
                v_max_alcanzada = 0.0
                steps_curva_izq = 0
                steps_curva_der = 0
                vuelta_completada = False

                obs = env.reset()
                break

    finally:
        env.close()


if __name__ == "__main__":
    main()