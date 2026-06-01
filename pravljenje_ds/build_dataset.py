"""
build_dataset.py
================
Generiše PNG dataset spiralnih i eliptičnih galaksija za CNN klasifikaciju.

Struktura izlaza
----------------
dataset/
├── train/
│   ├── spiral/       *.png
│   └── elliptical/   *.png
├── val/
│   ├── spiral/
│   └── elliptical/
├── test/
│   ├── spiral/
│   └── elliptical/
├── labels.csv        (path, label, split, seed, + parametri)
└── dataset_info.json (statistike, verzija, reprodukcija)

Pokretanje
----------
    python build_dataset.py                    # default: 2000 slika, 224x224
    python build_dataset.py --n 5000 --size 128 --out ./my_dataset
    python build_dataset.py --n 1000 --anomalies  # dodaje anomalije na deo slika
"""

import os
import json
import csv
import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")   # bez GUI — važno za server/batch generisanje
import matplotlib.pyplot as plt
from tqdm import tqdm

from galaxy_generator  import generate_spiral_galaxy, generate_elliptical_galaxy
from galaxy_anomalies  import add_random_anomalies


# ─────────────────────────────────────────────────────────────────────────────
#  Parametri varijacije — nasumično se biraju po uzorku
#  Svaki opseg je [min, max]; kategorički su liste za random choice
# ─────────────────────────────────────────────────────────────────────────────

SPIRAL_VARIATION = {
    "num_arms":    [2, 3, 4, 5, 6],
    "a":           (0.18, 0.38),
    "b":           (0.16, 0.30),
    "arm_spread":  (0.10, 0.28),
    "theta_max":   (4.5,  7.5),
    "core_sigma":  (0.5,  1.2),
}

ELLIPTICAL_VARIATION = {
    "axis_ratio":       (0.30, 0.98),   # E0 (krug) → E7 (jako spljoštena)
    "r_eff":            (2.5,  7.0),
    "sersic_n":         (2.0,  6.5),
    "position_angle":   (0.0, 180.0),
    "dust_lanes":       [True, False, False, False],  # 25% šansa za S0
}


def _rand_spiral_params(rng: np.random.Generator) -> dict:
    v = SPIRAL_VARIATION
    return {
        "num_arms":         int(rng.choice(v["num_arms"])),
        "a":                float(rng.uniform(*v["a"])),
        "b":                float(rng.uniform(*v["b"])),
        "arm_spread":       float(rng.uniform(*v["arm_spread"])),
        "theta_max":        float(rng.uniform(*v["theta_max"])),
        "core_sigma":       float(rng.uniform(*v["core_sigma"])),
        "num_stars":        int(rng.integers(10_000, 16_000)),
        # Spiralne: pretežno mlađe, ali postoje i "red and dead" spiralne
        # Opseg [-0.30, +0.20] — većinom plave, ali ne uvek
        "stellar_age_bias": float(rng.uniform(-0.30, 0.20)),
    }


def _rand_elliptical_params(rng: np.random.Generator) -> dict:
    v = ELLIPTICAL_VARIATION
    return {
        "axis_ratio":       float(rng.uniform(*v["axis_ratio"])),
        "r_eff":            float(rng.uniform(*v["r_eff"])),
        "sersic_n":         float(rng.uniform(*v["sersic_n"])),
        "position_angle":   float(rng.uniform(*v["position_angle"])),
        "dust_lanes":       bool(rng.choice(v["dust_lanes"])),
        "num_stars":        int(rng.integers(14_000, 22_000)),
        # Eliptične: pretežno starije, ali postoje i mlađe sa nedavnim starburst-om
        # Opseg [-0.05, +0.40] — većinom žuto-crvene, ali postoji preklapanje sa spiralnim
        "stellar_age_bias": float(rng.uniform(-0.05, 0.40)),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Renderovanje jedne galaksije u PNG
# ─────────────────────────────────────────────────────────────────────────────

def render_to_png(
    galaxy_data,
    path:        Path,
    img_size:    int   = 224,
    view_range:  float = 22.0,
    glow_layers: int   = 4,
    dpi:         int   = 100,
) -> None:
    """
    Renderuje GalaxyData direktno u PNG bez iscrtavanja na ekran.
    Veličina piksela = img_size x img_size.
    """
    fig_inches = img_size / dpi
    fig, ax = plt.subplots(figsize=(fig_inches, fig_inches), dpi=dpi)
    fig.patch.set_facecolor("#000008")
    ax.set_facecolor("#000008")

    gd = galaxy_data
    base_alpha = 0.05

    # ── glow slojevi ───────────────────────────────────────────
    for layer in range(glow_layers):
        scale = 1.0 + layer * 0.5
        alpha = base_alpha / (1 + layer * 0.45)
        mask_gas   = gd.labels == 2
        mask_other = ~mask_gas

        if mask_other.any():
            ax.scatter(gd.x[mask_other], gd.y[mask_other],
                       s=gd.sizes[mask_other] * scale,
                       c=gd.colors[mask_other],
                       alpha=alpha, linewidths=0, rasterized=True)
        if mask_gas.any():
            ax.scatter(gd.x[mask_gas], gd.y[mask_gas],
                       s=gd.sizes[mask_gas],
                       c=gd.colors[mask_gas],
                       alpha=0.025, linewidths=0, rasterized=True)

    # ── prave zvezde ───────────────────────────────────────────
    ax.scatter(gd.x, gd.y, s=gd.sizes, c=gd.colors,
               linewidths=0, rasterized=True)

    # ── centralni sjaj ─────────────────────────────────────────
    for rad, alp, col in [
        (3.5, 0.015, (0.4, 0.55, 1.0)),
        (1.8, 0.028, (0.6, 0.70, 1.0)),
        (0.7, 0.060, (1.0, 1.00, 1.0)),
    ]:
        ax.add_artist(plt.Circle((0, 0), radius=rad, color=col, alpha=alp))

    ax.set_aspect("equal")
    ax.set_xlim(-view_range, view_range)
    ax.set_ylim(-view_range, view_range)
    plt.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    fig.savefig(path, dpi=dpi, bbox_inches="tight",
                pad_inches=0, facecolor=fig.get_facecolor())
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
#  Glavni builder
# ─────────────────────────────────────────────────────────────────────────────

def build_dataset(
    n_total:       int   = 2000,
    img_size:      int   = 224,
    out_dir:       str   = "./dataset",
    split:         tuple = (0.70, 0.15, 0.15),
    balance:       float = 0.50,
    add_anomalies: bool  = True,          # uključeno po defaultu
    anomaly_prob:  float = 0.33,          # svaka treća galaksija (~33%)
    n_anomalies:   int   = None,          # None = nasumično 1 ili 2
    master_seed:   int   = 0,
    glow_layers:   int   = 4,
    dpi:           int   = 100,
    view_range:    float = 22.0,
    only_class:    str   = None,          # "spiral" | "elliptical" | None = obe
) -> Path:
    """
    Gradi kompletni PNG dataset za CNN klasifikaciju.

    Parametri
    ---------
    n_total       : ukupan broj slika (sve klase zajedno)
    img_size      : rezolucija slike u pikselima (img_size × img_size)
    out_dir       : putanja izlaznog direktorijuma
    split         : (train, val, test) udeli — moraju da sabiraju na 1.0
    balance       : udeo spiralnih galaksija (0.5 = 50/50)
    add_anomalies : da li dodati anomalije na deo uzoraka (default: True)
    anomaly_prob  : verovatnoća anomalije po uzorku (default: 0.33 ≈ svaka treća)
    n_anomalies   : broj anomalija po uzorku (None = nasumično 1 ili 2)
    master_seed   : seed za reprodukciju celog dataseta
    glow_layers   : broj blur/glow slojeva pri renderovanju
    dpi           : DPI renderera (img_size/dpi = veličina figure u incima)
    view_range    : vidljivi opseg koordinata (±view_range)
    only_class    : generiši samo jednu klasu ("spiral" ili "elliptical");
                    None = obe klase. Korisno za dopunu postojećeg dataseta.

    Vraća
    -----
    Path do out_dir
    """
    assert abs(sum(split) - 1.0) < 1e-6, "split mora da sabira na 1.0"
    assert 0.0 < balance < 1.0
    assert only_class in (None, "spiral", "elliptical"), \
        "only_class mora biti None, 'spiral' ili 'elliptical'"

    rng       = np.random.default_rng(master_seed)
    out_path  = Path(out_dir)
    splits    = ["train", "val", "test"]
    classes   = ["spiral", "elliptical"] if only_class is None else [only_class]

    # ── napravi direktorijume ──────────────────────────────────
    for sp in splits:
        for cl in classes:
            (out_path / sp / cl).mkdir(parents=True, exist_ok=True)

    # ── odredi split granice ───────────────────────────────────
    def split_counts(n):
        n_tr  = int(n * split[0])
        n_val = int(n * split[1])
        n_te  = n - n_tr - n_val
        return {"train": n_tr, "val": n_val, "test": n_te}

    if only_class == "spiral":
        n_spiral, n_ellip = n_total, 0
    elif only_class == "elliptical":
        n_spiral, n_ellip = 0, n_total
    else:
        n_spiral = int(n_total * balance)
        n_ellip  = n_total - n_spiral

    counts = {
        "spiral":     split_counts(n_spiral),
        "elliptical": split_counts(n_ellip),
    }

    print(f"\n{'─'*55}")
    print(f"  Dataset: {n_total} slika  |  {img_size}×{img_size}px  |  seed={master_seed}")
    if only_class:
        print(f"  Samo klasa: {only_class.upper()}  ({n_total} slika)")
    else:
        print(f"  Spiral: {n_spiral}  |  Elliptical: {n_ellip}")
    for sp in splits:
        total_sp = sum(counts[cl][sp] for cl in classes)
        detail   = "  ".join(f"{cl}={counts[cl][sp]}" for cl in classes)
        print(f"  {sp:<6}: {total_sp:>4}  ({detail})")
    print(f"{'─'*55}\n")

    rows      = []   # za labels.csv
    generated = 0
    t_start   = time.time()

    for label_name in classes:
        is_spiral = label_name == "spiral"
        label_int = 0 if is_spiral else 1

        for sp_name in splits:
            n_this = counts[label_name][sp_name]
            save_dir = out_path / sp_name / label_name

            desc = f"{sp_name}/{label_name}"
            for i in tqdm(range(n_this), desc=desc, unit="img", ncols=60):

                img_seed  = int(rng.integers(0, 2**31))
                anom_seed = int(rng.integers(0, 2**31))

                # ── parametri varijacije ───────────────────────
                if is_spiral:
                    params = _rand_spiral_params(rng)
                    gdata  = generate_spiral_galaxy(seed=img_seed, **params)
                else:
                    params = _rand_elliptical_params(rng)
                    gdata  = generate_elliptical_galaxy(seed=img_seed, **params)

                # ── anomalije (1 ili 2 nasumično izabrane) ────────
                applied_anomalies = []
                if add_anomalies and rng.random() < anomaly_prob:
                    gdata, applied_anomalies = add_random_anomalies(
                        gdata,
                        n_anomalies=n_anomalies,
                        seed=anom_seed,
                    )

                # ── čuvanje slike ──────────────────────────────
                fname    = f"{label_name}_{sp_name}_{i:05d}_s{img_seed}.png"
                fpath    = save_dir / fname
                rel_path = str(fpath.relative_to(out_path))

                render_to_png(
                    gdata, fpath,
                    img_size=img_size,
                    view_range=view_range,
                    glow_layers=glow_layers,
                    dpi=dpi,
                )

                # ── red u CSV ──────────────────────────────────
                row = {
                    "path":             rel_path,
                    "label":            label_int,
                    "label_name":       label_name,
                    "split":            sp_name,
                    "seed":             img_seed,
                    "has_anomaly":      int(len(applied_anomalies) > 0),
                    "n_anomalies":      len(applied_anomalies),
                    "anomaly_types":    "|".join(applied_anomalies) if applied_anomalies else "",
                    **{f"param_{k}": v for k, v in params.items()},
                }
                rows.append(row)
                generated += 1

    elapsed = time.time() - t_start

    # ── labels.csv ────────────────────────────────────────────
    # fieldnames mora da pokrije SVE kolone iz oba tipa galaksije
    # (spiralna i eliptična imaju različite param_* kolone)
    csv_path = out_path / "labels.csv"
    seen = {}
    for row in rows:
        for k in row:
            if k not in seen:
                seen[k] = None
    fieldnames = list(seen.keys())

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore",
                                restval="")   # prazno za kolone kojih nema u redu
        writer.writeheader()
        writer.writerows(rows)

    # ── dataset_info.json ─────────────────────────────────────
    info = {
        "version":      "1.1",
        "total_images": generated,
        "img_size":     img_size,
        "classes":      classes,
        "class_to_idx": {"spiral": 0, "elliptical": 1},
        "splits":       {
            sp: {cl: counts[cl][sp] for cl in classes}
            for sp in splits
        },
        "balance":        balance,
        "add_anomalies":  add_anomalies,
        "anomaly_prob":   anomaly_prob if add_anomalies else 0.0,
        "n_anomalies":    n_anomalies if n_anomalies else "1_or_2_random",
        "expected_anomaly_count": round(generated * anomaly_prob) if add_anomalies else 0,
        "master_seed":    master_seed,
        "glow_layers":    glow_layers,
        "view_range":     view_range,
        "dpi":            dpi,
        "elapsed_sec":    round(elapsed, 1),
        "sec_per_image":  round(elapsed / generated, 3),
    }
    with open(out_path / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"\n✓ Generisano {generated} slika za {elapsed:.1f}s "
          f"({elapsed/generated:.2f}s/slika)")
    print(f"  Izlaz: {out_path.resolve()}")
    print(f"  CSV:   {csv_path.name}  ({len(rows)} redova)\n")

    return out_path


# ─────────────────────────────────────────────────────────────────────────────
#  PyTorch DataLoader helper  (opcionalan, koristi se ako je torch dostupan)
# ─────────────────────────────────────────────────────────────────────────────

PYTORCH_EXAMPLE = '''
# ── Primer učitavanja u PyTorch ────────────────────────────────────────────
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

IMG_SIZE = 224

transform_train = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(180),       # galaksije nemaju "gore"
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.05, 0.05, 0.10],  # tamna pozadina
                         std= [0.15, 0.15, 0.20]),
])

transform_eval = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.05, 0.05, 0.10],
                         std= [0.15, 0.15, 0.20]),
])

train_ds = datasets.ImageFolder("dataset/train", transform=transform_train)
val_ds   = datasets.ImageFolder("dataset/val",   transform=transform_eval)
test_ds  = datasets.ImageFolder("dataset/test",  transform=transform_eval)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=4)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=4)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=4)

# Klase: train_ds.classes -> ['elliptical', 'spiral']
# Klasa 0 = elliptical, 1 = spiral  (ImageFolder sortira alfabetski)
'''


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Generiši PNG dataset galaksija za CNN klasifikaciju."
    )
    p.add_argument("--n",          type=int,   default=2000,        help="Ukupan broj slika")
    p.add_argument("--size",       type=int,   default=224,         help="Rezolucija (px)")
    p.add_argument("--out",        type=str,   default="./dataset", help="Izlazni direktorijum")
    p.add_argument("--split",      type=float, nargs=3,
                   default=[0.70, 0.15, 0.15],
                   metavar=("TRAIN", "VAL", "TEST"),
                   help="train/val/test udeli (default: 0.70 0.15 0.15)")
    p.add_argument("--balance",    type=float, default=0.50,        help="Udio spiralnih (0-1)")
    p.add_argument("--only",       type=str,   default=None,
                   choices=["spiral", "elliptical"],
                   help="Generiši samo jednu klasu (dopuna dataseta)")
    p.add_argument("--no_anomalies", action="store_true",           help="Isključi anomalije")
    p.add_argument("--anom_prob",  type=float, default=0.33,        help="Verovatnoća anomalije po uzorku (default: 0.33)")
    p.add_argument("--n_anom",     type=int,   default=None,        help="Tačan broj anomalija po uzorku (default: nasumično 1 ili 2)")
    p.add_argument("--seed",       type=int,   default=42,          help="Master seed")
    p.add_argument("--dpi",        type=int,   default=100,         help="DPI renderera")
    p.add_argument("--glow",       type=int,   default=4,           help="Broj glow slojeva")
    p.add_argument("--pytorch",    action="store_true",
                   help="Štampa PyTorch DataLoader primer kod")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.pytorch:
        print(PYTORCH_EXAMPLE)
    else:
        build_dataset(
            n_total        = args.n,
            img_size       = args.size,
            out_dir        = args.out,
            split          = tuple(args.split),
            balance        = args.balance,
            add_anomalies  = not args.no_anomalies,
            anomaly_prob   = args.anom_prob,
            n_anomalies    = args.n_anom,
            master_seed    = args.seed,
            glow_layers    = args.glow,
            dpi            = args.dpi,
            only_class     = args.only,
        )