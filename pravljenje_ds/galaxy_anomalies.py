"""
galaxy_anomalies.py
===================
Funkcije za generisanje anomalnih i specijalnih klasa galaksija,
namenjene proširenju ML trening seta iz galaxy_generator.py.

Nove labele
-----------
  4  = gravitacioni rep / tidal stream
  5  = AGN / kvazar (jezgro + džet)
  6  = interakcija galaksija (merging bridge)
  7  = supernova / transient
  8  = instrumentalni artefakt (cosmic ray, difrakcijoni krak)

Sve funkcije vraćaju GalaxyData i mogu se direktno konkatenirati
sa izlazom generate_spiral_galaxy() / generate_elliptical_galaxy().

Primer upotrebe
---------------
    from galaxy_generator  import generate_spiral_galaxy, plot_galaxy
    from galaxy_anomalies  import add_all_anomalies

    base   = generate_spiral_galaxy(seed=42)
    galaxy = add_all_anomalies(base, seed=42)
    fig    = plot_galaxy(galaxy, title="Spiralna sa anomalijama")
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Optional, List

# Uvoz iz glavnog modula — pretpostavlja se isti direktorijum
try:
    from galaxy_generator import GalaxyData, plot_galaxy
except ImportError:
    # fallback: kopija definicije ako se modul pokreće samostalno
    @dataclass
    class GalaxyData:
        x:        np.ndarray
        y:        np.ndarray
        colors:   np.ndarray
        sizes:    np.ndarray
        labels:   np.ndarray
        metadata: dict = field(default_factory=dict)

        def as_feature_matrix(self) -> np.ndarray:
            return np.column_stack([self.x, self.y, self.colors, self.sizes])


# ─────────────────────────────────────────────────────────────────────────────
#  Pomoćna: konkatenacija dva GalaxyData objekta
# ─────────────────────────────────────────────────────────────────────────────

def concat_galaxy_data(a: GalaxyData, b: GalaxyData) -> GalaxyData:
    """Spaja dva GalaxyData u jedan, metadata se merguje."""
    meta = {**a.metadata}
    meta.setdefault("anomalies", [])
    meta["anomalies"].extend(b.metadata.get("anomalies", [b.metadata.get("type", "unknown")]))

    return GalaxyData(
        x=np.concatenate([a.x, b.x]),
        y=np.concatenate([a.y, b.y]),
        colors=np.vstack([a.colors, b.colors]),
        sizes=np.concatenate([a.sizes, b.sizes]),
        labels=np.concatenate([a.labels, b.labels]),
        metadata=meta,
    )


# ═════════════════════════════════════════════════════════════════════════════
#  1.  TIDAL STREAM  (gravitacioni rep / luk)  →  label 4
# ═════════════════════════════════════════════════════════════════════════════

def generate_tidal_stream(
    host_x:      float = 0.0,
    host_y:      float = 0.0,
    n_streams:   int   = 2,
    n_pts:       int   = 1800,
    arc_radius:  float = 14.0,
    arc_spread:  float = 0.55,
    arc_length:  float = 1.8,       # u radijanima (maks 2π)
    brightness:  float = 0.65,
    seed:        Optional[int] = None,
) -> GalaxyData:
    """
    Gravitacioni repovi — tanki lučni mlazevi zvezda otrgnutih iz
    satelitske galaksije putem plimskih sila.

    Parametri
    ---------
    host_x/y    : centar galaksije domaćina
    n_streams   : broj repova (tipično 2 — vodeći i zaostajući)
    n_pts       : ukupan broj zvezda u svim repovima
    arc_radius  : srednji radijus luka od centra galaksije
    arc_spread  : σ širine repa (normalno na luk)
    arc_length  : dužina luka u radijanima
    brightness  : alpha / svetlina tačaka (repovi su subtilni)
    """
    rng = np.random.default_rng(seed)
    xs, ys, cs, ss = [], [], [], []

    pts_each = n_pts // n_streams

    for s in range(n_streams):
        # Svaki rep počinje na nasumičnom uglu, ide lučno
        start_angle = rng.uniform(0, 2 * np.pi)
        direction   = 1 if s % 2 == 0 else -1

        t      = np.linspace(0, arc_length * direction, pts_each)
        angles = start_angle + t

        # Radijus lagano raste duž repa (rep se širi)
        r_mean  = arc_radius * (1 + 0.08 * np.abs(t / arc_length))
        r_noise = rng.normal(0, arc_spread * (1 + np.abs(t) / arc_length), pts_each)
        r       = r_mean + r_noise

        x = host_x + r * np.cos(angles)
        y = host_y + r * np.sin(angles)
        xs.append(x); ys.append(y)

        # Stare zvezde — crvenkasto-bele
        alpha_grad = brightness * (1 - 0.5 * np.abs(t) / arc_length)  # svetliji bliže centru
        c = np.array([
            [0.9, 0.82 + rng.random() * 0.12, 0.65 + rng.random() * 0.20, float(a)]
            for a in alpha_grad
        ], dtype=np.float32).clip(0, 1)
        cs.append(c)
        ss.append(rng.uniform(0.2, 0.9, pts_each))

    # Ostatak zvezda ravnomerno duž oba repa (difuzne)
    n_extra = n_pts - pts_each * n_streams
    if n_extra > 0:
        ang_extra = rng.uniform(0, 2 * np.pi, n_extra)
        r_extra   = rng.normal(arc_radius, arc_spread * 2.5, n_extra)
        xs.append(host_x + r_extra * np.cos(ang_extra))
        ys.append(host_y + r_extra * np.sin(ang_extra))
        cs.append(np.array([
            [0.85, 0.80, 0.68, brightness * 0.35]
            for _ in range(n_extra)
        ], dtype=np.float32))
        ss.append(rng.uniform(0.15, 0.55, n_extra))

    return GalaxyData(
        x=np.concatenate(xs).astype(np.float32),
        y=np.concatenate(ys).astype(np.float32),
        colors=np.vstack(cs).astype(np.float32),
        sizes=np.concatenate(ss).astype(np.float32),
        labels=np.full(n_pts, 4, dtype=np.int8),
        metadata={"type": "tidal_stream", "n_streams": n_streams,
                  "arc_radius": arc_radius, "seed": seed,
                  "anomalies": ["tidal_stream"]},
    )


# ═════════════════════════════════════════════════════════════════════════════
#  2.  AGN / KVAZAR  (aktivno galaktičko jezgro + džet)  →  label 5
# ═════════════════════════════════════════════════════════════════════════════

def generate_agn(
    host_x:       float = 0.0,
    host_y:       float = 0.0,
    jet_length:   float = 12.0,
    jet_angle:    float = 35.0,     # stepeni od x-ose
    jet_opening:  float = 4.0,      # poluugao konusa džeta u stepenima
    n_jet_pts:    int   = 900,
    n_core_pts:   int   = 300,
    core_radius:  float = 0.25,
    seed:          Optional[int] = None,
) -> GalaxyData:
    """
    Aktivno galaktičko jezgro sa relativističkim džetovima.

    Modeluje:
    - Tačkasto sjajno jezgro (supermassive BH akrecioni disk)
    - Dva suprotna plazmena džeta (konusna geometrija)
    - Slabi kontra-džet (realističan asimetrični sjaj)

    Parametri
    ---------
    jet_length   : dužina džeta od centra
    jet_angle    : ugao džeta u stepenima
    jet_opening  : ugaona širina konusa džeta
    n_jet_pts    : broj čestica u džetovima
    n_core_pts   : broj zvezda / tačaka u sjajnom jezgru
    core_radius  : veličina centralnog sjaja
    """
    rng = np.random.default_rng(seed)
    xs, ys, cs, ss = [], [], [], []

    ja  = np.deg2rad(jet_angle)
    jop = np.deg2rad(jet_opening)

    for direction in [1, -1]:   # primarni i kontra-džet
        n   = n_jet_pts if direction == 1 else n_jet_pts // 3
        dist = rng.uniform(0.4, jet_length, n) ** 0.7 * jet_length ** 0.3

        # Konusni rasip: raste linearno sa distancom
        spread = rng.uniform(-jop, jop, n) * (dist / jet_length)
        angle  = ja + spread

        x = host_x + direction * dist * np.cos(angle)
        y = host_y + direction * dist * np.sin(angle)
        xs.append(x); ys.append(y)

        # Boja: primarni džet jasnoplavi (sinhrotronska radijacija),
        #        kontra-džet bledoplav / beli
        fade = (1.0 - 0.7 * dist / jet_length).clip(0.05, 1.0)  # (N,) niz
        if direction == 1:
            c = np.column_stack([
                0.3 * fade,
                0.6 * fade + 0.2,
                np.ones(len(fade)),
                (0.75 * fade + 0.05).clip(0, 1),
            ]).astype(np.float32).clip(0, 1)
        else:
            c = np.column_stack([
                0.5 * fade,
                0.6 * fade,
                0.9 * fade,
                (0.35 * fade + 0.03).clip(0, 1),
            ]).astype(np.float32).clip(0, 1)

        cs.append(c)
        ss.append(rng.uniform(1.0, 4.5, n) * (1 - dist / (jet_length * 1.5)).clip(0.1, 1))

    # ── sjajno jezgro ──────────────────────────────────────────
    cx = host_x + rng.normal(0, core_radius * 0.3, n_core_pts)
    cy = host_y + rng.normal(0, core_radius * 0.3, n_core_pts)
    cc = np.array([
        [1.0, 0.97, 0.88, 0.98]
        for _ in range(n_core_pts)
    ], dtype=np.float32)

    xs.append(cx); ys.append(cy)
    cs.append(cc)
    ss.append(rng.uniform(2.0, 8.0, n_core_pts))

    total = sum(len(x) for x in xs)
    return GalaxyData(
        x=np.concatenate(xs).astype(np.float32),
        y=np.concatenate(ys).astype(np.float32),
        colors=np.vstack(cs).astype(np.float32),
        sizes=np.concatenate(ss).astype(np.float32),
        labels=np.full(total, 5, dtype=np.int8),
        metadata={"type": "agn", "jet_length": jet_length,
                  "jet_angle": jet_angle, "seed": seed,
                  "anomalies": ["agn"]},
    )


# ═════════════════════════════════════════════════════════════════════════════
#  3.  INTERAKCIJA GALAKSIJA  (merging bridge)  →  label 6
# ═════════════════════════════════════════════════════════════════════════════

def generate_merger_bridge(
    galaxy1_center: tuple = (-8.0, 3.0),
    galaxy2_center: tuple = ( 8.0, -3.0),
    n_bridge_pts:   int   = 2400,
    bridge_width:   float = 1.4,
    n_debris_pts:   int   = 900,
    seed:           Optional[int] = None,
) -> GalaxyData:
    """
    Zvezdani most i ruševinski oblak između dve galaksije u interakciji.

    Modeluje:
    - Linearni most zvezda koji ih spaja (gravitacioni most)
    - Razleten zvezdani debris oko oba centra
    - Strujanje materije duž mosta (blagi sinusoidalni luk)

    Parametri
    ---------
    galaxy1/2_center : koordinate centara dve galaksije
    n_bridge_pts     : broj tačaka u mostu
    bridge_width     : σ debljine mosta
    n_debris_pts     : difuzne zvezde razbacane oko oba centra
    """
    rng = np.random.default_rng(seed)
    xs, ys, cs, ss = [], [], [], []

    x1, y1 = galaxy1_center
    x2, y2 = galaxy2_center
    dx, dy  = x2 - x1, y2 - y1
    length  = np.sqrt(dx**2 + dy**2)

    # ── most ──────────────────────────────────────────────────
    t        = rng.beta(1.5, 1.5, n_bridge_pts)   # gusto u sredini
    xb_base  = x1 + t * dx
    yb_base  = y1 + t * dy

    # Lagani lučni luk (gravitaciona krivina)
    bow      = 0.12 * length * np.sin(t * np.pi)
    perp_x   = -dy / length
    perp_y   =  dx / length

    xb = xb_base + bow * perp_x + rng.normal(0, bridge_width, n_bridge_pts) * perp_x
    yb = yb_base + bow * perp_y + rng.normal(0, bridge_width, n_bridge_pts) * perp_y
    xs.append(xb); ys.append(yb)

    # Boja: mešavina mlađih (plavo) i srednje starih zvezda
    c = np.array([
        [0.6 + rng.random() * 0.3, 0.75 + rng.random() * 0.2, 1.0, 0.70 + rng.random() * 0.25]
        for _ in range(n_bridge_pts)
    ], dtype=np.float32).clip(0, 1)
    cs.append(c)
    ss.append(rng.uniform(0.3, 1.8, n_bridge_pts))

    # ── debris oko oba centra ──────────────────────────────────
    for cx, cy in [galaxy1_center, galaxy2_center]:
        nd  = n_debris_pts // 2
        r   = rng.exponential(length * 0.22, nd)
        ang = rng.uniform(0, 2 * np.pi, nd)
        xd  = cx + r * np.cos(ang)
        yd  = cy + r * np.sin(ang)
        xs.append(xd); ys.append(yd)

        cd = np.array([
            [0.85 + rng.random() * 0.15, 0.78 + rng.random() * 0.15,
             0.60 + rng.random() * 0.30, 0.50 + rng.random() * 0.35]
            for _ in range(nd)
        ], dtype=np.float32).clip(0, 1)
        cs.append(cd)
        ss.append(rng.uniform(0.2, 1.4, nd))

    total = sum(len(x) for x in xs)
    return GalaxyData(
        x=np.concatenate(xs).astype(np.float32),
        y=np.concatenate(ys).astype(np.float32),
        colors=np.vstack(cs).astype(np.float32),
        sizes=np.concatenate(ss).astype(np.float32),
        labels=np.full(total, 6, dtype=np.int8),
        metadata={"type": "merger_bridge",
                  "galaxy1_center": galaxy1_center,
                  "galaxy2_center": galaxy2_center,
                  "seed": seed, "anomalies": ["merger_bridge"]},
    )


# ═════════════════════════════════════════════════════════════════════════════
#  4.  SUPERNOVA / TRANSIENT  →  label 7
# ═════════════════════════════════════════════════════════════════════════════

def generate_supernovae(
    host_galaxy:    Optional[GalaxyData] = None,
    n_supernovae:   int   = 3,
    min_r:          float = 1.5,      # min distanca od centra
    max_r:          float = 15.0,
    n_pts_each:     int   = 120,
    bloom_radius:   float = 0.8,
    seed:           Optional[int] = None,
) -> GalaxyData:
    """
    Jarke izolovane tačke van jezgra — supernove ili drugi tranzienti.

    Svaka supernova se modeluje kao:
    - Centralna ultrasjajna tačka
    - Mala Gaussovska maglica ostataka (supernova remnant, SNR)
    - Difuzni bloom svetlosti oko nje

    Parametri
    ---------
    host_galaxy  : ako je prosleđen, SN-e se postavljaju unutar x/y opsega
    n_supernovae : koliko supernovinih događaja generisati
    min/max_r    : opseg radijusa gde se postavljaju
    n_pts_each   : tačke u SNR oblaku oko svake SN
    bloom_radius : σ svetlosnog cveta
    """
    rng  = np.random.default_rng(seed)
    xs, ys, cs, ss = [], [], [], []

    for _ in range(n_supernovae):
        r   = rng.uniform(min_r, max_r)
        ang = rng.uniform(0, 2 * np.pi)
        cx  = r * np.cos(ang)
        cy  = r * np.sin(ang)

        sn_type = rng.choice(["Ia", "II", "Ib"])

        # Boja po tipu
        if sn_type == "Ia":    # termonuklearna — bijelo-plava
            base_c = np.array([0.85, 0.90, 1.00, 1.0], dtype=np.float32)
        elif sn_type == "II":  # kolaps jezgra — crvenkasto-bela
            base_c = np.array([1.00, 0.75, 0.50, 1.0], dtype=np.float32)
        else:                  # stripped — zelenkasto-plava
            base_c = np.array([0.60, 0.95, 0.80, 1.0], dtype=np.float32)

        # ── SNR oblak ──────────────────────────────────────────
        snr_r   = rng.rayleigh(bloom_radius * 0.7, n_pts_each)
        snr_ang = rng.uniform(0, 2 * np.pi, n_pts_each)
        xr = cx + snr_r * np.cos(snr_ang)
        yr = cy + snr_r * np.sin(snr_ang)
        xs.append(xr); ys.append(yr)

        fade = np.exp(-snr_r / bloom_radius)
        c_snr = np.outer(fade, base_c).astype(np.float32).clip(0, 1)
        c_snr[:, 3] = (fade * 0.7).clip(0.03, 0.85)
        cs.append(c_snr)
        ss.append(rng.uniform(2.0, 14.0, n_pts_each) * fade.clip(0.1, 1))

        # ── centralna tačka ────────────────────────────────────
        xs.append(np.array([cx], dtype=np.float32))
        ys.append(np.array([cy], dtype=np.float32))
        cs.append(base_c.reshape(1, 4))
        ss.append(np.array([55.0]))     # jarko i veliko

    total = sum(len(x) for x in xs)
    return GalaxyData(
        x=np.concatenate(xs).astype(np.float32),
        y=np.concatenate(ys).astype(np.float32),
        colors=np.vstack(cs).astype(np.float32),
        sizes=np.concatenate(ss).astype(np.float32),
        labels=np.full(total, 7, dtype=np.int8),
        metadata={"type": "supernovae", "n_supernovae": n_supernovae,
                  "seed": seed, "anomalies": ["supernovae"]},
    )


# ═════════════════════════════════════════════════════════════════════════════
#  5.  INSTRUMENTALNI ARTEFAKTI  →  label 8
# ═════════════════════════════════════════════════════════════════════════════

def generate_artifacts(
    n_cosmic_rays:  int   = 6,
    n_diff_spikes:  int   = 2,
    n_hot_pixels:   int   = 15,
    field_size:     float = 22.0,
    seed:           Optional[int] = None,
) -> GalaxyData:
    """
    Instrumentalni šum koji se javlja u pravim teleskopskim snimcima.

    Tri vrste:
    - **Cosmic rays** — oštri linearni tragovi naelektrisanih čestica
    - **Difrakcijoni krakovi** — krstasti sjaj od jakih zvezda (teleskopska optika)
    - **Hot pixels** — nasumično zasićeni pikseli CCD-a

    Parametri
    ---------
    n_cosmic_rays  : broj kosmičkih zraka (linearni tragovi)
    n_diff_spikes  : broj zvezda sa difrakcionim krakovima
    n_hot_pixels   : broj zasićenih piksela
    field_size     : poluveličina vidnog polja (±field_size)
    """
    rng = np.random.default_rng(seed)
    xs, ys, cs, ss = [], [], [], []

    # ── kosmički zraci (oštri linijski tragovi) ────────────────
    for _ in range(n_cosmic_rays):
        x0   = rng.uniform(-field_size, field_size)
        y0   = rng.uniform(-field_size, field_size)
        ang  = rng.uniform(0, np.pi)
        leng = rng.uniform(1.5, 6.0)
        n    = int(leng * 80)

        t    = np.linspace(-leng / 2, leng / 2, n)
        xc   = x0 + t * np.cos(ang) + rng.normal(0, 0.03, n)
        yc   = y0 + t * np.sin(ang) + rng.normal(0, 0.03, n)
        xs.append(xc); ys.append(yc)

        # Boja: belo-plava, uniformno sjajna duž traga
        cs.append(np.tile([0.95, 0.95, 1.00, 0.90], (n, 1)).astype(np.float32))
        ss.append(np.full(n, rng.uniform(1.5, 4.0)))

    # ── difrakcijoni krakovi (krstasti spike od sjajne zvezde) ─
    for _ in range(n_diff_spikes):
        sx = rng.uniform(-field_size * 0.6, field_size * 0.6)
        sy = rng.uniform(-field_size * 0.6, field_size * 0.6)
        spike_len = rng.uniform(4.0, 10.0)
        n_per_arm = 200

        for spike_ang in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:  # 4 kraka
            t      = np.linspace(0.3, spike_len, n_per_arm)
            fade   = np.exp(-t / (spike_len * 0.5))
            xsp    = sx + t * np.cos(spike_ang) + rng.normal(0, 0.08, n_per_arm)
            ysp    = sy + t * np.sin(spike_ang) + rng.normal(0, 0.08, n_per_arm)
            xs.append(xsp); ys.append(ysp)

            c = np.zeros((n_per_arm, 4), dtype=np.float32)
            c[:, :3] = [0.95, 0.97, 1.00]
            c[:,  3] = (fade * 0.85).clip(0.02, 0.85)
            cs.append(c)
            ss.append(fade * 6.0 + 0.5)

        # Centralna zvezda
        xs.append(np.array([sx])); ys.append(np.array([sy]))
        cs.append(np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32))
        ss.append(np.array([30.0]))

    # ── hot pixels ─────────────────────────────────────────────
    hx = rng.uniform(-field_size, field_size, n_hot_pixels)
    hy = rng.uniform(-field_size, field_size, n_hot_pixels)
    xs.append(hx); ys.append(hy)

    # Šareni zasićeni pikseli — nasumična boja, puna zasićenost
    hp_c = np.array([
        [rng.random() * 0.4 + 0.6, rng.random() * 0.4 + 0.6,
         rng.random() * 0.4 + 0.6, 1.0]
        for _ in range(n_hot_pixels)
    ], dtype=np.float32).clip(0, 1)
    cs.append(hp_c)
    ss.append(rng.uniform(8.0, 25.0, n_hot_pixels))

    total = sum(len(x) for x in xs)
    return GalaxyData(
        x=np.concatenate(xs).astype(np.float32),
        y=np.concatenate(ys).astype(np.float32),
        colors=np.vstack(cs).astype(np.float32),
        sizes=np.concatenate(ss).astype(np.float32),
        labels=np.full(total, 8, dtype=np.int8),
        metadata={"type": "artifacts",
                  "n_cosmic_rays": n_cosmic_rays,
                  "n_diff_spikes": n_diff_spikes,
                  "n_hot_pixels": n_hot_pixels,
                  "seed": seed, "anomalies": ["artifacts"]},
    )


# ═════════════════════════════════════════════════════════════════════════════
#  6.  CONVENIENCE: dodaj sve anomalije na jednu galaksiju
# ═════════════════════════════════════════════════════════════════════════════

def add_all_anomalies(
    base:           GalaxyData,
    tidal:          bool = True,
    agn:            bool = True,
    merger:         bool = False,    # isklj. po default-u jer pomera centar
    supernovae:     bool = True,
    artifacts:      bool = True,
    seed:           Optional[int] = None,
) -> GalaxyData:
    """
    Dodaje odabrane anomalije na postojeći GalaxyData objekat.

    Parametri
    ---------
    base       : osnovna galaksija (iz galaxy_generator.py)
    tidal      : dodaj gravitacioni rep
    agn        : dodaj AGN jezgro + džetove
    merger     : dodaj zvezani most (drugi objekat van kadra)
    supernovae : dodaj supernove
    artifacts  : dodaj instrumentalni šum
    seed       : master seed (svaka anomalija dobija derivovan seed)

    Vraća
    -----
    GalaxyData sa svim komponentama
    """
    rng    = np.random.default_rng(seed)
    result = base

    if tidal:
        result = concat_galaxy_data(result, generate_tidal_stream(seed=int(rng.integers(0, 2**31))))

    if agn:
        result = concat_galaxy_data(result, generate_agn(
            jet_angle=float(rng.uniform(0, 180)),
            seed=int(rng.integers(0, 2**31))
        ))

    if merger:
        far_x = float(rng.choice([-1, 1]) * rng.uniform(14, 20))
        far_y = float(rng.uniform(-5, 5))
        result = concat_galaxy_data(result, generate_merger_bridge(
            galaxy1_center=(0.0, 0.0),
            galaxy2_center=(far_x, far_y),
            seed=int(rng.integers(0, 2**31))
        ))

    if supernovae:
        result = concat_galaxy_data(result, generate_supernovae(seed=int(rng.integers(0, 2**31))))

    if artifacts:
        result = concat_galaxy_data(result, generate_artifacts(seed=int(rng.integers(0, 2**31))))

    return result


# ═════════════════════════════════════════════════════════════════════════════
#  7.  SELEKTIVNO: dodaj 1-2 nasumično izabrane anomalije
# ═════════════════════════════════════════════════════════════════════════════

# Sve dostupne anomalije sa težinama (verovatnoćama izbora)
# merger je isključen jer pomera percipirani centar galaksije
_ANOMALY_POOL = [
    ("tidal",      0.30),   # čest, subtilan
    ("agn",        0.25),   # čest u survey-ima
    ("supernovae", 0.25),   # čest, lak za prepoznati
    ("artifacts",  0.20),   # instrumentalni šum
]
_ANOMALY_NAMES  = [a[0] for a in _ANOMALY_POOL]
_ANOMALY_WEIGHTS = np.array([a[1] for a in _ANOMALY_POOL], dtype=float)
_ANOMALY_WEIGHTS /= _ANOMALY_WEIGHTS.sum()   # normalizacija


def add_random_anomalies(
    base:       GalaxyData,
    n_anomalies: int = None,    # None = nasumično 1 ili 2
    seed:        Optional[int] = None,
) -> tuple:
    """
    Dodaje 1 ili 2 nasumično izabrane anomalije na galaksiju.
    Za razliku od add_all_anomalies(), nikad ne dodaje sve odjednom.

    Parametri
    ---------
    base         : osnovna galaksija
    n_anomalies  : tačan broj anomalija (1 ili 2); None = nasumično
    seed         : seed za reprodukciju

    Vraća
    -----
    (GalaxyData, list[str])  — galaksija sa anomalijama + lista imena anomalija
    """
    rng = np.random.default_rng(seed)

    if n_anomalies is None:
        n_anomalies = int(rng.choice([1, 2]))

    # Bira bez ponavljanja, po težinama
    chosen = list(rng.choice(
        _ANOMALY_NAMES,
        size=min(n_anomalies, len(_ANOMALY_NAMES)),
        replace=False,
        p=_ANOMALY_WEIGHTS,
    ))

    result = base

    for name in chosen:
        anom_seed = int(rng.integers(0, 2**31))

        if name == "tidal":
            result = concat_galaxy_data(
                result, generate_tidal_stream(seed=anom_seed))

        elif name == "agn":
            result = concat_galaxy_data(
                result, generate_agn(
                    jet_angle=float(rng.uniform(0, 180)),
                    seed=anom_seed))

        elif name == "supernovae":
            result = concat_galaxy_data(
                result, generate_supernovae(
                    n_supernovae=int(rng.integers(1, 3)),   # 1 ili 2 SN
                    seed=anom_seed))

        elif name == "artifacts":
            result = concat_galaxy_data(
                result, generate_artifacts(
                    n_cosmic_rays=int(rng.integers(2, 5)),
                    n_diff_spikes=int(rng.integers(0, 2)),
                    n_hot_pixels=int(rng.integers(5, 15)),
                    seed=anom_seed))

    return result, chosen


# ═════════════════════════════════════════════════════════════════════════════
#  DEMO
# ═════════════════════════════════════════════════════════════════════════════

LABEL_NAMES = {
    0: "disk/krak",
    1: "jezgro",
    2: "gas/prašina",
    3: "halo",
    4: "tidal stream",
    5: "AGN/džet",
    6: "merger bridge",
    7: "supernova",
    8: "artefakt",
}

LABEL_COLORS_VIZ = {
    0: "#4488ff",
    1: "#ffdd88",
    2: "#2255aa",
    3: "#886633",
    4: "#ff8844",
    5: "#44ffee",
    6: "#ff44aa",
    7: "#ffffff",
    8: "#ff4444",
}


def plot_anomaly_labels(data: GalaxyData, figsize=(12, 12)) -> plt.Figure:
    """
    Vizualizuje galaksiju bojom po labelama — korisno za inspekciju trening seta.
    Normalna vizualizacija: koristiti plot_galaxy() iz galaxy_generator.py.
    """
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#050510")
    ax.set_facecolor("#050510")

    present_labels = np.unique(data.labels)

    for lbl in present_labels:
        mask = data.labels == lbl
        color = LABEL_COLORS_VIZ.get(int(lbl), "#888888")
        alpha = 0.15 if lbl in (2, 3) else 0.70
        size  = data.sizes[mask].clip(0.3, 6.0)

        ax.scatter(
            data.x[mask], data.y[mask],
            s=size, c=color, alpha=alpha,
            label=f"{lbl}: {LABEL_NAMES.get(int(lbl), '?')}  ({mask.sum():,})",
            linewidths=0, rasterized=True
        )

    legend = ax.legend(
        loc="upper right", framealpha=0.25,
        labelcolor="white", fontsize=9,
        facecolor="#0a0a20", edgecolor="#334"
    )

    ax.set_aspect("equal")
    ax.set_xlim(-25, 25); ax.set_ylim(-25, 25)
    plt.axis("off")
    plt.tight_layout(pad=0)
    return fig


if __name__ == "__main__":
    # Uvoz ovde jer demo zahteva oba modula u istom direktorijumu
    from galaxy_generator import generate_spiral_galaxy, generate_elliptical_galaxy, plot_galaxy

    print("Generisanje spiralne galaksije sa svim anomalijama...")
    base   = generate_spiral_galaxy(seed=42)
    # Za elipticnu: base = generate_elliptical_galaxy(seed=42)
    galaxy = add_all_anomalies(base, seed=42)

    print(f"  Ukupno tačaka : {len(galaxy.x):,}")
    print(f"  Feature matrix: {galaxy.as_feature_matrix().shape}")
    print("\n  Distribucija labela:")
    for lbl, name in LABEL_NAMES.items():
        count = int((galaxy.labels == lbl).sum())
        if count > 0:
            print(f"    [{lbl}] {name:<16} : {count:>6,}")

    print("\nPlot 1: realistična vizualizacija")
    fig1 = plot_galaxy(galaxy, title="Spiralna galaksija sa anomalijama")
    plt.show()

    print("Plot 2: labele po bojama")
    fig2 = plot_anomaly_labels(galaxy)
    plt.show()