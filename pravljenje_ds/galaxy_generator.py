"""
galaxy_generator.py
===================
Funkcije za generisanje realističnih galaksija pogodnih za vizualizaciju
i kao ulaz u ML modele (numpy array output).

Autori: Claude + korisnik
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────
#  Tip koji funkcija vraća
# ─────────────────────────────────────────────

@dataclass
class GalaxyData:
    """
    Kontejner za sve podatke jedne generisane galaksije.

    Atributi
    --------
    x, y        : koordinate svih tačaka  (N,)
    colors      : RGBA boja svake tačke   (N, 4)
    sizes       : veličina markera        (N,)
    labels      : semantička oznaka svake tačke:
                    0 = spiralni krak / disk
                    1 = jezgro (bulge)
                    2 = gasni oblak (nebula)
                    3 = halo zvezde
    metadata    : rečnik sa parametrima korišćenim pri generisanju
    """
    x:        np.ndarray
    y:        np.ndarray
    colors:   np.ndarray
    sizes:    np.ndarray
    labels:   np.ndarray
    metadata: dict = field(default_factory=dict)

    def as_feature_matrix(self) -> np.ndarray:
        """
        Vraća matricu oblika (N, 7):
          [x, y, R, G, B, A, size]
        Korisno kao direktan ulaz u ML model.
        """
        return np.column_stack([
            self.x, self.y,
            self.colors,      # R G B A  → 4 kolone
            self.sizes
        ])


# ─────────────────────────────────────────────
#  Pomoćna: boja zvezde
# ─────────────────────────────────────────────

def _star_color(rand: float, alpha: float = 1.0, age_bias: float = 0.0) -> np.ndarray:
    """
    Realistična boja zvezde na osnovu slučajnog broja [0, 1).

    age_bias : pomera distribuciju ka starijim (>0) ili mlađim (<0) zvezdam.
               Opseg [-0.5, +0.5]. 0 = neutralno.
               +0.4 = tipična eliptična,  -0.3 = aktivni spiralni krak
    """
    r = float(np.clip(rand + age_bias, 0.0, 0.999))
    if r < 0.50:           # mlade plave / bijelo-plave
        c = [0.55 + r * 0.3, 0.75 + r * 0.25, 1.0, alpha]
    elif r < 0.85:         # žuto-bele (poput Sunca)
        v = 0.80 + r * 0.20
        c = [v, v * 0.97, v * 0.88, alpha]
    elif r < 0.95:         # narandžasto-žute
        c = [1.0, 0.75 + r * 0.15, 0.45 + r * 0.15, alpha]
    else:                  # stare crvene džinovske
        c = [1.0, 0.35 + r * 0.25, 0.20 + r * 0.15, alpha]
    return np.array(c, dtype=np.float32).clip(0, 1)


# ═══════════════════════════════════════════════════════════
#  1.  SPIRALNA GALAKSIJA
# ═══════════════════════════════════════════════════════════

def generate_spiral_galaxy(
    num_stars:        int   = 14_000,
    num_arms:         int   = 4,
    a:                float = 0.28,
    b:                float = 0.22,
    arm_spread:       float = 0.18,
    arm_twist:        float = 0.09,
    theta_min:        float = 0.5,
    theta_max:        float = 6.2,
    core_stars:       int   = 5_000,
    core_sigma:       float = 0.75,
    halo_stars:       int   = 1_200,
    halo_radius:      float = 22.0,
    num_gas_clouds:   int   = 2_200,
    gas_inner_r:      float = 2.5,
    gas_outer_r:      float = 18.0,
    stellar_age_bias: float = 0.0,    # >0 = starije (toplije boje), <0 = mlađe (plavije)
    seed:             Optional[int] = None,
) -> GalaxyData:
    """
    Generiše logaritamsku spiralnu galaksiju.

    Parametri
    ---------
    num_stars       : ukupan broj zvezda u spiralnim krakovima
    num_arms        : broj spiralnih krakova
    a, b            : parametri log-spirale  r = a * exp(b * θ)
    arm_spread      : σ radijalnog šuma (debljina kraka)
    arm_twist       : σ tangencijalnog šuma (uvijanje kraka)
    theta_min/max   : opseg ugla koji svaka zvezda dobija
    core_stars      : broj zvezda u centralnom buljdžu
    core_sigma      : σ Gaussovog jezgra
    halo_stars      : zvezde u sfernom halou
    halo_radius     : maksimalni radijus haloa
    num_gas_clouds  : broj čestica gasnog oblaka
    gas_inner/outer : opseg radijalnog raspona gasa
    stellar_age_bias: pomera distribuciju boja ka starim (+) ili mladim (-) zvezdam.
                      Opseg [-0.4, +0.4]. Npr. +0.3 = "red and dead" spiralna,
                      -0.3 = aktivna Sa/Sb sa dosta OB zvezda.
    seed            : fiksira slučajne brojeve (reproducibilnost)

    Vraća
    -----
    GalaxyData
    """
    rng = np.random.default_rng(seed)

    xs, ys, cs, ss, lbls = [], [], [], [], []

    # ── spiralni krakovi ───────────────────────────────────────
    n_per_arm = num_stars // num_arms

    for arm_idx in range(num_arms):
        offset = arm_idx * (2 * np.pi / num_arms)
        theta  = rng.uniform(theta_min, theta_max * np.pi, n_per_arm)

        r_spiral = a * np.exp(b * theta)

        # mešavina radijalnog i tangencijalnog šuma
        r_noise  = rng.normal(0, arm_spread * (1 + theta / (theta_max * np.pi)), n_per_arm)
        t_noise  = rng.normal(0, arm_twist,  n_per_arm)

        r     = np.abs(r_spiral + r_noise)
        angle = theta + offset + t_noise

        xs.append(r * np.cos(angle))
        ys.append(r * np.sin(angle))

        rands = rng.random(n_per_arm)
        # stariji krakovi imaju malo više crvenih; age_bias pomera celu galaksiju
        bias  = arm_idx * 0.04 + stellar_age_bias
        c_arr = np.array([_star_color(max(0, min(1, v)), age_bias=bias) for v in rands])
        cs.append(c_arr)
        ss.append(rng.uniform(0.4, 2.2, n_per_arm))
        lbls.append(np.zeros(n_per_arm, dtype=np.int8))

    # ── jezgro (bulge) ─────────────────────────────────────────
    cx = rng.normal(0, core_sigma, core_stars)
    cy = rng.normal(0, core_sigma, core_stars)
    # bulge: tople žuto-bele zvezde
    cc = np.array([
        np.array([1.0, 0.92 + rng.random() * 0.08, 0.62 + rng.random() * 0.15, 0.95],
                 dtype=np.float32).clip(0, 1)
        for _ in range(core_stars)
    ])

    xs.append(cx); ys.append(cy)
    cs.append(cc)
    ss.append(rng.uniform(0.8, 3.5, core_stars))
    lbls.append(np.ones(core_stars, dtype=np.int8))

    # ── halo zvezde ────────────────────────────────────────────
    halo_r   = rng.uniform(0, halo_radius, halo_stars) ** 0.5 * halo_radius ** 0.5
    halo_ang = rng.uniform(0, 2 * np.pi, halo_stars)
    hx = halo_r * np.cos(halo_ang)
    hy = halo_r * np.sin(halo_ang)
    hc = np.array([_star_color(rng.random() * 0.6 + 0.35, alpha=0.55,
                               age_bias=stellar_age_bias) for _ in range(halo_stars)])

    xs.append(hx); ys.append(hy)
    cs.append(hc)
    ss.append(rng.uniform(0.2, 1.2, halo_stars))
    lbls.append(np.full(halo_stars, 3, dtype=np.int8))

    # ── gasni oblaci ───────────────────────────────────────────
    # Raspored duž spiralnih krakova, ne uniformno po prstenu
    gas_ang = rng.uniform(0, 2 * np.pi, num_gas_clouds)
    # Koncentrisani bliže krakovima, ne po celom disku
    gas_r   = rng.uniform(gas_inner_r, gas_outer_r * 0.65, num_gas_clouds)
    gx = gas_r * np.cos(gas_ang) + rng.normal(0, 1.2, num_gas_clouds)
    gy = gas_r * np.sin(gas_ang) + rng.normal(0, 1.2, num_gas_clouds)

    # Boja: miks roze H-alpha, plave O-III i crvenkaste maglice — ne samo plava
    gc_list = []
    for _ in range(num_gas_clouds):
        nebula_type = rng.random()
        if nebula_type < 0.40:
            # H-alpha emisiona maglica — roze/crvena
            c = [0.85 + rng.random() * 0.15,
                 0.20 + rng.random() * 0.25,
                 0.30 + rng.random() * 0.25,
                 0.022]
        elif nebula_type < 0.70:
            # O-III / plavo-zelena
            c = [0.15 + rng.random() * 0.25,
                 0.55 + rng.random() * 0.30,
                 0.80 + rng.random() * 0.20,
                 0.018]
        else:
            # Difuzna prašina — bledo žućkasto-siva
            c = [0.60 + rng.random() * 0.25,
                 0.55 + rng.random() * 0.20,
                 0.40 + rng.random() * 0.20,
                 0.015]
        gc_list.append(np.array(c, dtype=np.float32).clip(0, 1))
    gc = np.array(gc_list)

    xs.append(gx); ys.append(gy)
    cs.append(gc)
    # Manji markeri — gas je suptilan, ne dominira slikom
    ss.append(rng.uniform(8, 55, num_gas_clouds))
    lbls.append(np.full(num_gas_clouds, 2, dtype=np.int8))

    # ── sklapanje ──────────────────────────────────────────────
    x_all  = np.concatenate(xs).astype(np.float32)
    y_all  = np.concatenate(ys).astype(np.float32)
    c_all  = np.vstack(cs).astype(np.float32)
    s_all  = np.concatenate(ss).astype(np.float32)
    l_all  = np.concatenate(lbls)

    return GalaxyData(
        x=x_all, y=y_all, colors=c_all, sizes=s_all, labels=l_all,
        metadata=dict(
            type="spiral", num_arms=num_arms, a=a, b=b,
            total_points=len(x_all), seed=seed
        )
    )


# ═══════════════════════════════════════════════════════════
#  2.  ELIPSOIDNA (ELIPTIČKA) GALAKSIJA
# ═══════════════════════════════════════════════════════════

def generate_elliptical_galaxy(
    num_stars:      int   = 18_000,
    axis_ratio:     float = 0.55,
    r_eff:          float = 4.0,
    sersic_n:       float = 4.0,
    r_max:          float = 20.0,
    position_angle: float = 30.0,
    core_fraction:  float = 0.10,
    halo_fraction:  float = 0.06,
    dust_lanes:     bool  = False,
    stellar_age_bias: float = 0.25,   # eliptične su po defaultu starije nego spiralne
    seed:           Optional[int] = None,
) -> GalaxyData:
    """
    Generiše eliptičku galaksiju sa Sérsic profilom sjaja.

    Parametri
    ---------
    num_stars       : ukupan broj točkica
    axis_ratio      : odnos kratke i duge poluose (b/a)
    r_eff           : efektivni (half-light) radijus
    sersic_n        : Sérsic indeks  (1=Exp disk, 4=de Vaucouleurs, ≥6=cD)
    r_max           : maksimalni radijus  (tačke van se odbacuju)
    position_angle  : rotacija galaksije (stepeni, od x-ose)
    core_fraction   : deo zvezda u kompaktnom jezgru
    halo_fraction   : deo zvezda u difuznom halou
    dust_lanes      : dodaje tamnu prašinsku traku (S0 galaksija)
    stellar_age_bias: pomera distribuciju boja ka starim (+) ili mladim (-) zvezdam.
                      Default +0.25 — eliptične su pretežno starije populacije,
                      ali nije fiksirano: vrednosti [-0.1, +0.4] daju realnu varijaciju.
    seed            : fiksira slučajne brojeve

    Vraća
    -----
    GalaxyData
    """
    rng = np.random.default_rng(seed)
    pa  = np.deg2rad(position_angle)

    xs, ys, cs, ss, lbls = [], [], [], [], []

    # ── Sérsic profil: uzorkovanje radijusa ───────────────────
    # Koristimo inverznu CDF (aproksimacija), napominjemo da pravi
    # Sérsic zahteva numerički integral; ovo je Monte Carlo reject.
    def sersic_sample(n_pts: int) -> np.ndarray:
        """Sérsic radijusi – rejection sampling po I(r) * r dr."""
        b_n   = 2 * sersic_n - 1 / 3 + 4 / (405 * sersic_n)  # Ciotti aprox
        r_all = []
        batch = max(n_pts * 6, 50_000)
        while len(r_all) < n_pts:
            r_try = rng.uniform(0, r_max, batch)
            # normalizovana Sérsic intenzitet (do na konstantu)
            intensity = np.exp(-b_n * ((r_try / r_eff) ** (1 / sersic_n) - 1))
            # PDF ∝ I(r) * r
            prob  = intensity * r_try
            prob /= prob.max()
            mask  = rng.random(batch) < prob
            r_all.extend(r_try[mask])
        return np.array(r_all[:n_pts], dtype=np.float32)

    # ── disk zvezde ───────────────────────────────────────────
    n_disk = int(num_stars * (1 - core_fraction - halo_fraction))
    r_disk = sersic_sample(n_disk)
    phi    = rng.uniform(0, 2 * np.pi, n_disk)

    # elipsoidna distorzija + rotacija
    x_e = r_disk * np.cos(phi)
    y_e = r_disk * np.sin(phi) * axis_ratio
    x_rot = x_e * np.cos(pa) - y_e * np.sin(pa)
    y_rot = x_e * np.sin(pa) + y_e * np.cos(pa)

    # boja: default ka starim K/M zvezdam, ali age_bias kontroliše koliko
    rands = rng.random(n_disk)
    disk_colors = np.array([
        _star_color(v, alpha=0.85, age_bias=stellar_age_bias)
        for v in rands
    ])

    xs.append(x_rot); ys.append(y_rot)
    cs.append(disk_colors)
    ss.append(rng.uniform(0.3, 1.8, n_disk))
    lbls.append(np.zeros(n_disk, dtype=np.int8))

    # ── kompaktno jezgro ───────────────────────────────────────
    n_core = int(num_stars * core_fraction)
    cx = rng.normal(0, r_eff * 0.08, n_core)
    cy = rng.normal(0, r_eff * 0.08 * axis_ratio, n_core)
    cx_r = cx * np.cos(pa) - cy * np.sin(pa)
    cy_r = cx * np.sin(pa) + cy * np.cos(pa)
    core_c = np.array([
        np.array([1.0, 0.90 + rng.random() * 0.10, 0.65 + rng.random() * 0.20, 0.95],
                 dtype=np.float32).clip(0, 1)
        for _ in range(n_core)
    ])
    xs.append(cx_r); ys.append(cy_r)
    cs.append(core_c)
    ss.append(rng.uniform(0.8, 3.8, n_core))
    lbls.append(np.ones(n_core, dtype=np.int8))

    # ── difuzni halo ───────────────────────────────────────────
    n_halo = int(num_stars * halo_fraction)
    hr     = rng.uniform(0, r_max, n_halo) ** 0.6 * r_max ** 0.4
    hphi   = rng.uniform(0, 2 * np.pi, n_halo)
    hx = hr * np.cos(hphi)
    hy = hr * np.sin(hphi)
    halo_c = np.array([
        _star_color(rng.random() * 0.6 + 0.35, alpha=0.40, age_bias=stellar_age_bias)
        for _ in range(n_halo)
    ])
    xs.append(hx); ys.append(hy)
    cs.append(halo_c)
    ss.append(rng.uniform(0.15, 0.90, n_halo))
    lbls.append(np.full(n_halo, 3, dtype=np.int8))

    # ── prašinska traka (opciono, S0 galaksija) ────────────────
    if dust_lanes:
        n_dust = 600
        dust_x = rng.uniform(-r_max * 0.65, r_max * 0.65, n_dust)
        dust_y = rng.normal(0, r_eff * 0.06, n_dust)
        dx_r   = dust_x * np.cos(pa) - dust_y * np.sin(pa)
        dy_r   = dust_x * np.sin(pa) + dust_y * np.cos(pa)
        dust_c = np.tile([0.08, 0.06, 0.05, 0.45], (n_dust, 1)).astype(np.float32)
        xs.append(dx_r); ys.append(dy_r)
        cs.append(dust_c)
        ss.append(rng.uniform(30, 120, n_dust))
        lbls.append(np.full(n_dust, 2, dtype=np.int8))  # koristimo label 2 za prašinu

    # ── sklapanje ──────────────────────────────────────────────
    x_all = np.concatenate(xs).astype(np.float32)
    y_all = np.concatenate(ys).astype(np.float32)
    c_all = np.vstack(cs).astype(np.float32)
    s_all = np.concatenate(ss).astype(np.float32)
    l_all = np.concatenate(lbls)

    return GalaxyData(
        x=x_all, y=y_all, colors=c_all, sizes=s_all, labels=l_all,
        metadata=dict(
            type="elliptical", axis_ratio=axis_ratio, r_eff=r_eff,
            sersic_n=sersic_n, position_angle=position_angle,
            total_points=len(x_all), seed=seed
        )
    )


# ═══════════════════════════════════════════════════════════
#  3.  VIZUALIZACIJA
# ═══════════════════════════════════════════════════════════

def plot_galaxy(
    data:        GalaxyData,
    title:       str  = "",
    figsize:     tuple = (10, 10),
    xlim:        tuple = (-25, 25),
    ylim:        tuple = (-25, 25),
    glow_layers: int   = 5,
    glow_core_r: float = 2.5,
    save_path:   Optional[str] = None,
    dpi:         int   = 150,
) -> plt.Figure:
    """
    Vizualizuje GalaxyData objekat sa višeslojnim glow efektom.

    Parametri
    ---------
    data         : izlaz generate_*_galaxy()
    title        : naslov slike (prazan = bez naslova)
    figsize      : dimenzije figure u incima
    xlim, ylim   : vidljivi opseg koordinata
    glow_layers  : broj slojeva blur/glow efekta za sve tačke
    glow_core_r  : radijus centralnog sjaja (Circle)
    save_path    : ako nije None, slika se čuva na tom putu
    dpi          : rezolucija pri čuvanju

    Vraća
    -----
    matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#000005")
    ax.set_facecolor("#000005")

    # ── glow slojevi (sve tačke, više prolaza sa rasponom) ────
    base_alpha = 0.055
    for layer in range(glow_layers):
        scale  = 1.0 + layer * 0.45
        alpha  = base_alpha / (1 + layer * 0.4)
        sizes  = data.sizes * scale

        # gasne čestice (label 2) ostaju krupne, ostali su mali
        mask_gas   = data.labels == 2
        mask_other = ~mask_gas

        if mask_other.any():
            ax.scatter(
                data.x[mask_other], data.y[mask_other],
                s=sizes[mask_other], c=data.colors[mask_other],
                alpha=alpha, linewidths=0, rasterized=True
            )
        if mask_gas.any():
            ax.scatter(
                data.x[mask_gas], data.y[mask_gas],
                s=data.sizes[mask_gas], c=data.colors[mask_gas],
                alpha=0.03, linewidths=0, rasterized=True
            )

    # ── jednom, pravi prikaz bez glow-a (oštre zvezde) ────────
    ax.scatter(
        data.x, data.y,
        s=data.sizes, c=data.colors,
        alpha=None,   # colors već imaju alpha kanal
        linewidths=0, rasterized=True
    )

    # ── centralni glow ─────────────────────────────────────────
    for radius, alpha, color in [
        (glow_core_r * 3.0, 0.018, (0.5, 0.6, 1.0)),
        (glow_core_r * 1.8, 0.030, (0.6, 0.7, 1.0)),
        (glow_core_r * 0.9, 0.055, (0.8, 0.85, 1.0)),
        (glow_core_r * 0.3, 0.120, (1.0,  1.0, 1.0)),
    ]:
        ax.add_artist(plt.Circle((0, 0), radius=radius, color=color, alpha=alpha))

    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    plt.axis("off")

    if title:
        ax.set_title(title, color="white", fontsize=14, pad=12,
                     fontfamily="monospace")

    plt.tight_layout(pad=0)

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())

    return fig


# ═══════════════════════════════════════════════════════════
#  4.  DEMO  (python galaxy_generator.py)
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("Generisanje spiralne galaksije...")
    spiral = generate_spiral_galaxy(seed=42)
    print(f"  Tačaka ukupno : {len(spiral.x):,}")
    print(f"  Feature matrix: {spiral.as_feature_matrix().shape}")
    print(f"  Metapodaci    : {spiral.metadata}")

    fig_s = plot_galaxy(spiral, title="Spiralna galaksija  (4 kraka, log-spirala)")
    plt.show()

    print("\nGenerisanje eliptičke galaksije...")
    ellip = generate_elliptical_galaxy(
        axis_ratio=0.60, sersic_n=4, position_angle=45, dust_lanes=True, seed=7
    )
    print(f"  Tačaka ukupno : {len(ellip.x):,}")
    print(f"  Feature matrix: {ellip.as_feature_matrix().shape}")
    print(f"  Metapodaci    : {ellip.metadata}")

    fig_e = plot_galaxy(ellip, title="Eliptička galaksija  (S0, Sérsic n=4, prašinska traka)")
    plt.show()