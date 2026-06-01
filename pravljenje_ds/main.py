import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# PARAMETRI
# -----------------------------
num_stars = 12000
num_arms = 4

a = 0.25
b = 0.22

# -----------------------------
# FIGURA
# -----------------------------
fig = plt.figure(figsize=(10, 10))
ax = plt.axes()

# Crna pozadina
fig.patch.set_facecolor("black")
ax.set_facecolor("black")

# -----------------------------
# SPIRALNI KRAKOVI
# -----------------------------
all_x = []
all_y = []
all_colors = []

for arm in range(num_arms):

    arm_offset = arm * (2 * np.pi / num_arms)

    theta = np.random.uniform(0.5, 6 * np.pi, num_stars // num_arms)

    # spiralna linija
    r_spiral = a * np.exp(b * theta)

    # KLJUČ: mali perpendicular noise (ne radialni)
    radial_noise = np.random.normal(0, 0.15, len(theta))
    tangential_noise = np.random.normal(0, 0.08, len(theta))

    r = r_spiral + radial_noise

    angle = theta + arm_offset + tangential_noise

    x = r * np.cos(angle)
    y = r * np.sin(angle)

    all_x.extend(x)
    all_y.extend(y)

    # boje zvezda
    for _ in theta:

        rand = np.random.rand()

        # mlade plave
        if rand < 0.55:
            color = (
                0.5 + np.random.rand() * 0.3,
                0.7 + np.random.rand() * 0.3,
                1.0
            )

        # bele
        elif rand < 0.9:
            color = (
                0.8 + np.random.rand() * 0.2,
                0.8 + np.random.rand() * 0.2,
                0.8 + np.random.rand() * 0.2
            )

        # crvene stare
        else:
            color = (
                1.0,
                0.6 + np.random.rand() * 0.2,
                0.4 + np.random.rand() * 0.2
            )

        all_colors.append(color)

# -----------------------------
# CENTRALNO JEZGRO
# -----------------------------
core_x = np.random.normal(0, 0.8, 4000)
core_y = np.random.normal(0, 0.8, 4000)

core_colors = [
    (
        1.0,
        0.9 + np.random.rand() * 0.1,
        0.6
    )
    for _ in range(len(core_x))
]

# -----------------------------
# GAS OBLAZI (NEBULA)
# -----------------------------
gas_x = []
gas_y = []
gas_colors = []

num_clouds = 2000

for _ in range(num_clouds):
    angle = np.random.uniform(0, 2 * np.pi)
    radius = np.random.uniform(3, 20)

    cx = radius * np.cos(angle) + np.random.normal(0, 2.0)
    cy = radius * np.sin(angle) + np.random.normal(0, 2.0)

    gas_x.append(cx)
    gas_y.append(cy)

    gas_colors.append((
        0.4 + np.random.rand() * 0.3,
        0.6 + np.random.rand() * 0.3,
        1.0
    ))



# -----------------------------
# CRTANJE - BLUR SPIRALNIH KRAKOVA
# -----------------------------
for i in range(5):
    ax.scatter(
        all_x,
        all_y,
        s=np.random.uniform(0.5, 2.5, len(all_x)) * (1 + i * 0.3),
        c=all_colors,
        alpha=0.06
    )

# -----------------------------
# JEZGRO
# -----------------------------
ax.scatter(
    core_x,
    core_y,
    s=np.random.uniform(1, 4, len(core_x)),
    c=core_colors,
    alpha=0.9
)

# -----------------------------
# GAS LAYER (OBLAK)
# -----------------------------
ax.scatter(
    gas_x,
    gas_y,
    s=np.random.uniform(20, 140, len(gas_x)),
    c=gas_colors,
    alpha=0.03
)

# -----------------------------
# GLOW JEZGRA
# -----------------------------
for size, alpha in [(9000, 0.02), (6000, 0.03), (3000, 0.05)]:
    glow = plt.Circle(
        (0, 0),
        radius=size / 1000,
        color=(0.6, 0.7, 1.0),
        alpha=alpha
    )
    ax.add_artist(glow)

# -----------------------------
# ESTETIKA
# -----------------------------
ax.set_aspect("equal")
plt.axis("off")

plt.xlim(-25, 25)
plt.ylim(-25, 25)

plt.show()