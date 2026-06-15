import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from entorno.track_env import TrackEnv

# =========================
# CONFIG
# =========================

EXP = "exp_03_16_2_as_steps"
def make_env():
    return TrackEnv(render_mode="human")

def main():

    # =========================
    # ENV VECTOR + NORMALIZE
    # =========================
    env = DummyVecEnv([make_env])

    env = VecNormalize.load(
        f"experimentos/{EXP}/vecnormalize.pkl",
        env
    )

    env.training = False
    env.norm_reward = False

    # =========================
    # LOAD MODEL
    # =========================
    model = PPO.load(f"experimentos/{EXP}/modelo")

    obs = env.reset()

    # =========================
    # MÉTRICAS
    # =========================
    distancia_total = 0.0
    reward_total = 0.0
    steps = 0

    # ⚠️ acceder al entorno real
    real_env = env.envs[0]
    longitud_pista = real_env.frenet.longitud_pista

    try:
        num_episodios = 10
        for ep in range(num_episodios):

            obs = env.reset()

            distancia_total = 0.0
            reward_total = 0.0
            steps = 0
            
            while True:

                action, _ = model.predict(obs, deterministic=True)

                # estado anterior
                s_prev = np.mean([b.s for b in real_env.bloqueadoras])

                # step
                obs, reward, done, info = env.step(action)

                s_new = np.mean([b.s for b in real_env.bloqueadoras])

                # =========================
                # AVANCE ROBUSTO
                # =========================
                delta = s_new - s_prev
                if delta > longitud_pista / 2:
                    delta -= longitud_pista
                elif delta < -longitud_pista / 2:
                    delta += longitud_pista

                distancia_total += delta
                reward_total += reward[0]   # ⚠️ VecEnv devuelve array
                steps += 1

                real_env.render()

                # =========================
                # FIN EPISODIO
                # =========================
                if done:

                    print("\n🏁 EPISODIO TERMINADO")
                    print(f"Distancia total: {distancia_total:.2f} m")
                    print(f"Reward total: {reward_total:.2f}")
                    print(f"Steps: {steps}")

    

                    break

    finally:
        env.close()


if __name__ == "__main__":
    main()