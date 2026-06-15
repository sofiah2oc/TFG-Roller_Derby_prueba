import pandas as pd
import matplotlib.pyplot as plt

EXP = "exp_02_16_2"

data = pd.read_csv(f"experimentos/{EXP}/monitor.csv", skiprows=1)

rolling = data["r"].rolling(50).mean()

plt.figure(figsize=(10, 5))

plt.plot(data["r"], alpha=0.3, label="Reward")
plt.plot(rolling, label="Media móvil (50)")

plt.xlabel("Episodio")
plt.ylabel("Reward")
plt.title(f"Experimento: {EXP}")

plt.legend()
plt.grid(True, alpha=0.3)

# Guardar en la carpeta del experimento
plt.savefig(
    f"experimentos/{EXP}/reward.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()