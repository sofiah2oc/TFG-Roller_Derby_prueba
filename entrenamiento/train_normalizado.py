import sys
import os
import json
import shutil


import torch, numpy as np, random

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env

from entorno.track_env import TrackEnv

from stable_baselines3.common.callbacks import BaseCallback

class EpisodioCallback(BaseCallback):
    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                print(f"📊 Episodio | reward: {info['episode']['r']:.2f} | len: {info['episode']['l']}")
        return True


CONFIG_PATH = "entrenamiento/config/exp_02.json"


with open(CONFIG_PATH) as f:
    config = json.load(f)

EXP_NAME = config["nombre"]
BASE_DIR = "experimentos"
EXP_DIR = os.path.join(BASE_DIR, EXP_NAME)

print("\n" + "="*50)
print(f"Experimento: {EXP_NAME}")
print(f"Directorio:  {EXP_DIR}")
print("="*50)

respuesta = input("¿Iniciar entrenamiento? [s/n]: ").strip().lower()

if respuesta != "s":
    print("❌ Entrenamiento cancelado.")
    sys.exit(0)

print("✅ Iniciando entrenamiento...\n")

modelo_path = os.path.join(EXP_DIR, "modelo.zip")

if os.path.exists(modelo_path):
    print(f"⚠️ Ya existe un modelo en: {modelo_path}")

    respuesta = input(
        "Se sobrescribirá el entrenamiento existente. ¿Continuar? [s/n]: "
    ).strip().lower()

    if respuesta != "s":
        print("❌ Operación cancelada.")
        sys.exit(0)

os.makedirs(EXP_DIR, exist_ok=True)

# guardar copia de la configuración usada
with open(os.path.join(EXP_DIR, "config_usada.json"), "w") as f:
    json.dump(config, f, indent=4)

seed = config.get("seed", None)



if seed is not None:

    print(f"🌱 Usando semilla: {seed}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


#Crear entorno vectorizado para entrenamiento

def make_env():
    env = TrackEnv(render_mode=None)
    env = Monitor(env, EXP_DIR)
    return env


# check del entorno (muy recomendable)
check_env(TrackEnv(render_mode=None))

env = DummyVecEnv([make_env])

usar_normalizacion = config.get("normalizacion", "no")

if usar_normalizacion == "si":
    print("🟢 Normalización ACTIVADA (solo obs)")
    env = VecNormalize(env, norm_obs=True, norm_reward=False)
    vec_path = os.path.join(EXP_DIR, "vecnormalize.pkl")
else:
    print("🔴 Normalización DESACTIVADA")
    vec_path = None


model = PPO(
    config["policy"],
    env,
    learning_rate=config["learning_rate"],
    n_steps=config["n_steps"],
    batch_size=config["batch_size"],
    seed=seed,
    verbose=1
)

model.learn(
    total_timesteps=config["total_timesteps"]
)

model.save(os.path.join(EXP_DIR, "modelo"))

if usar_normalizacion == "si":
    env.save(vec_path)

env.close()