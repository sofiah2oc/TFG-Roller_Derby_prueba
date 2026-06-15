import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from entorno.track_env import TrackEnv


EXP = "exp_02_16_2"
N_EPISODIOS = 100


def make_env():
    return TrackEnv(render_mode=None)


def main():

    env = DummyVecEnv([make_env])

    env = VecNormalize.load(
        f"experimentos/{EXP}/vecnormalize.pkl",
        env
    )

    env.training = False
    env.norm_reward = False

    model = PPO.load(
        f"experimentos/{EXP}/modelo"
    )

    rewards = []

    lista_colisiones = []
    lista_expulsiones = []
    lista_salidas = []
    lista_contactos_ilegales = []
    lista_contrasentidos = []

    exitos = 0
    derrotas = 0

    for ep in range(N_EPISODIOS):

        obs = env.reset()

        reward_ep = 0

        while True:

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, done, info = env.step(action)

            reward_ep += reward[0]

            if done[0]:

                datos = info[0]

                rewards.append(reward_ep)

                if datos["exito"]:
                    exitos += 1
                else:
                    derrotas += 1

                lista_colisiones.append(
                    datos["colisiones"]
                )

                lista_expulsiones.append(
                    datos["expulsiones_jammer"]
                )

                lista_salidas.append(
                    datos["salidas_bloqueadoras"]
                )
                
                lista_contactos_ilegales.append(
                    datos["contactos_ilegales"]
                )

                lista_contrasentidos.append(
                    datos["contrasentidos"]
                )

                break

    # =========================
    # ESTADÍSTICAS
    # =========================

    reward_medio = np.mean(rewards)
    reward_std = np.std(rewards)

    colisiones_medias = np.mean(lista_colisiones)
    colisiones_std = np.std(lista_colisiones)

    expulsiones_medias = np.mean(lista_expulsiones)
    expulsiones_std = np.std(lista_expulsiones)

    salidas_medias = np.mean(lista_salidas)
    salidas_std = np.std(lista_salidas)

    contactos_ilegales_medios = np.mean(lista_contactos_ilegales)
    contactos_ilegales_std = np.std(lista_contactos_ilegales)

    contrasentidos_medios = np.mean(lista_contrasentidos)
    contrasentidos_std = np.std(lista_contrasentidos)

    # =========================
    # RESULTADOS
    # =========================

    print("\n==============================")
    print("RESULTADOS EVALUACIÓN")
    print("==============================")

    print(f"Episodios: {N_EPISODIOS}")

    print(f"\nReward medio: {reward_medio:.2f}")
    print(f"Reward std: {reward_std:.2f}")

    print(
        f"\nÉxitos: {exitos}/{N_EPISODIOS}"
        f" ({100*exitos/N_EPISODIOS:.1f}%)"
    )

    print(
        f"Derrotas: {derrotas}/{N_EPISODIOS}"
        f" ({100*derrotas/N_EPISODIOS:.1f}%)"
    )

    print(
        f"\nColisiones medias: "
        f"{colisiones_medias:.2f} ± {colisiones_std:.2f}"
    )

    print(
        f"Expulsiones de jammer medias: "
        f"{expulsiones_medias:.2f} ± {expulsiones_std:.2f}"
    )

    print(
        f"Salidas de pista medias: "
        f"{salidas_medias:.2f} ± {salidas_std:.2f}"
    )

    print(
        f"Contactos ilegales medios: "
        f"{contactos_ilegales_medios:.2f} ± {contactos_ilegales_std:.2f}"
    )

    print(
        f"Colisiones contra sentido medias: "
        f"{contrasentidos_medios:.2f} ± {contrasentidos_std:.2f}"
    )

    env.close()


if __name__ == "__main__":
    main()