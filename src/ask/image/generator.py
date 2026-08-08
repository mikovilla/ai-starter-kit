"""Synthetic grayscale test-image generation, reproducible from a fixed seed."""
from __future__ import annotations

from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise ImportError(
        "ask.image requires numpy. Install it with: "
        'pip install "ai-starter-kit[image]"'
    ) from exc

DEFAULT_SHARP_EDGES = {
    "background": 0.12,
    "square": {"y": (36, 116), "x": (28, 108), "value": 0.95},
    "rectangle": {"y": (150, 232), "x": (40, 104), "value": 0.62},
    "disc": {"center": (70, 186), "radius": 40, "value": 0.80},
    "v_bar": {"x": (150, 158), "value": 1.0},
    "h_bar": {"y": (128, 134), "value": 0.45},
    "diagonal": {"offset": (20, 140), "width_px": 3, "value": 1.0},
}

DEFAULT_SMOOTH_BLOBS = {
    "n_blobs": 7,
    "margin_px": 30,
    "sigma_range": (22, 48),
    "amplitude_range": (0.4, 1.0),
}

DEFAULT_TEXTURE_CHECKER = {
    "square_px": 8,
}

DEFAULT_NOISY_SHAPES = {
    "background": 0.35,
    "noise_sigma": 0.15,
    "discs": (
        {"center": (80, 80), "radius": 45, "value": 0.85},
        {"center": (180, 170), "radius": 55, "value": 0.15},
        {"center": (60, 195), "radius": 28, "value": 0.65},
    ),
    "bar": {"y": (200, 216), "value": 0.95},
    "structure": "3 discs + 1 bar, then additive Gaussian noise, clipped",
}

DEFAULT_MIXED_SCENE = {
    "layout": "vertical thirds: smooth | hard-edged | textured",
    "blob_centers": ((70, 45), (180, 60), (120, 30)),
    "blob_sigma": 40,
    "smooth_scale": 0.7,
    "smooth_offset": 0.15,
    "hard_block": {"y": (60, 200), "x": (96, 150), "value": 0.95},
    "hole": {"y": (110, 150), "x": (110, 136), "value": 0.10},
    "texture_x_start": 170,
    "grating_cycles": 24,
    "grating_angle_deg": 25.0,
    "grating_offset": 0.5,
    "grating_amplitude": 0.35,
    "noise_sigma": 0.03,
}

DEFAULT_LOCALIZATION = {
    "f1_cycles": 8,
    "f2_cycles": 96,
    "display_scale": 1.5,
    "crossfade_width_px": 32,
}


def _norm01(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def _merge(default: dict, override: dict | None) -> dict:
    """Copy `default`, replacing top-level (or one-level-nested) keys found in `override`."""
    merged = {k: (dict(v) if isinstance(v, dict) else v) for k, v in default.items()}
    if not override:
        return merged
    for key, value in override.items():
        base = merged.get(key)
        if isinstance(base, dict) and isinstance(value, dict):
            merged[key] = {**base, **value}
        else:
            merged[key] = value
    return merged


class SyntheticImageGenerator:
    """Builds reproducible synthetic grayscale test images spanning a complexity gradient.

    Each image "recipe" (sharp edges, smooth blobs, noisy shapes, mixed scene, and the
    localization pair) has its own dict of tunable parameters, defaulting to the values
    below. Pass a partial dict to the matching `*_params` constructor argument to override
    just the fields you care about - the rest fall back to the defaults.
    """

    _SPECS = (
        ("01_flat_gradient", "Flat / simple", "flat_gradient"),
        ("02_sharp_edges", "Sharp edges, low texture", "sharp_edges"),
        ("03_smooth_blobs", "Smooth gradient field", "smooth_blobs"),
        ("04_texture_checker", "High texture / periodic", "texture_checker"),
        ("05_noisy_shapes", "Noisy / busy scene", "noisy_shapes"),
        ("06_mixed_scene", "Mixed content", "mixed_scene"),
    )
    _LOC_LABELS = {
        "loc_A_split": "A - f1 | f2 side by side",
        "loc_B_superposed": "B - f1 + f2 everywhere",
    }

    def __init__(
        self,
        size=256,
        seed=20260808,
        *,
        sharp_edges_params=None,
        smooth_blobs_params=None,
        texture_checker_params=None,
        noisy_shapes_params=None,
        mixed_scene_params=None,
        localization_params=None,
    ):
        self.size = size
        self.seed = seed
        self.sharp_edges_params = _merge(DEFAULT_SHARP_EDGES, sharp_edges_params)
        self.smooth_blobs_params = _merge(DEFAULT_SMOOTH_BLOBS, smooth_blobs_params)
        self.texture_checker_params = _merge(DEFAULT_TEXTURE_CHECKER, texture_checker_params)
        self.noisy_shapes_params = _merge(DEFAULT_NOISY_SHAPES, noisy_shapes_params)
        self.mixed_scene_params = _merge(DEFAULT_MIXED_SCENE, mixed_scene_params)
        self.localization_params = _merge(DEFAULT_LOCALIZATION, localization_params)

    # ------------------------------------------------------------ geometry helpers

    def _grid(self):
        return np.mgrid[0 : self.size, 0 : self.size]

    def _grating(self, freq_cycles: float, angle_deg: float = 0.0) -> np.ndarray:
        """Sinusoid of `freq_cycles` cycles across the full frame."""
        y, x = self._grid()
        t = np.deg2rad(angle_deg)
        proj = x * np.cos(t) + y * np.sin(t)
        return np.sin(2 * np.pi * freq_cycles * proj / self.size)

    def _disc(self, cy: int, cx: int, r: int) -> np.ndarray:
        y, x = self._grid()
        return ((y - cy) ** 2 + (x - cx) ** 2) <= r * r

    def _rng(self, spawn_key: int) -> np.random.Generator:
        """A reproducible substream for one image kind, independent of build order."""
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(spawn_key,)))

    # ------------------------------------------------------------- image recipes

    def flat_gradient(self):
        p = {"kind": "linear horizontal ramp", "range": (0.0, 1.0)}
        n = self.size
        return np.tile(np.linspace(*p["range"], n), (n, 1)), p

    def sharp_edges(self):
        p = self.sharp_edges_params
        n = self.size
        sq, rect, disc = p["square"], p["rectangle"], p["disc"]
        vbar, hbar, diag = p["v_bar"], p["h_bar"], p["diagonal"]
        im = np.full((n, n), p["background"])
        im[sq["y"][0] : sq["y"][1], sq["x"][0] : sq["x"][1]] = sq["value"]
        im[rect["y"][0] : rect["y"][1], rect["x"][0] : rect["x"][1]] = rect["value"]
        im[self._disc(*disc["center"], disc["radius"])] = disc["value"]
        im[:, vbar["x"][0] : vbar["x"][1]] = vbar["value"]
        im[hbar["y"][0] : hbar["y"][1], :] = hbar["value"]
        y, x = self._grid()
        oy, ox = diag["offset"]
        im[np.abs((y - oy) - (x - ox)) < diag["width_px"]] = diag["value"]
        return im, p

    def smooth_blobs(self):
        p = self.smooth_blobs_params
        n = self.size
        rng = self._rng(0)
        y, x = self._grid()
        im = np.zeros((n, n))
        centres, sigmas, amps = [], [], []
        for _ in range(p["n_blobs"]):
            cy, cx = rng.integers(p["margin_px"], n - p["margin_px"], size=2)
            s = rng.uniform(*p["sigma_range"])
            a = rng.uniform(*p["amplitude_range"])
            im += a * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * s * s))
            centres.append([int(cy), int(cx)])
            sigmas.append(round(float(s), 2))
            amps.append(round(float(a), 3))
        params = {**p, "centres": centres, "sigmas": sigmas, "amplitudes": amps}
        return _norm01(im), params

    def texture_checker(self):
        # Squares aligned to the sampling grid is a deliberate choice tied to a Haar
        # transform's block size, and will not survive an arbitrary pixel shift.
        p = self.texture_checker_params
        n = self.size
        sq = p["square_px"]
        params = {**p, "period_px": sq * 2, "fundamental_cycles": n // (sq * 2)}
        cell = (np.arange(n) // sq) % 2
        board = np.logical_xor(cell[:, None], cell[None, :]).astype(np.float64)
        return board, params

    def noisy_shapes(self):
        p = self.noisy_shapes_params
        n = self.size
        rng = self._rng(1)
        im = np.full((n, n), p["background"])
        for d in p["discs"]:
            im[self._disc(*d["center"], d["radius"])] = d["value"]
        bar = p["bar"]
        im[bar["y"][0] : bar["y"][1], :] = bar["value"]
        im = np.clip(im + rng.normal(0.0, p["noise_sigma"], (n, n)), 0.0, 1.0)
        return im, p

    def mixed_scene(self):
        p = self.mixed_scene_params
        n = self.size
        rng = self._rng(2)
        y, x = self._grid()
        im = np.zeros((n, n))
        for cy, cx in p["blob_centers"]:                                    # smooth left
            im += np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * p["blob_sigma"] ** 2))
        im = _norm01(im) * p["smooth_scale"] + p["smooth_offset"]
        hb = p["hard_block"]                                                 # hard block, middle
        im[hb["y"][0] : hb["y"][1], hb["x"][0] : hb["x"][1]] = hb["value"]
        hole = p["hole"]                                                     # hole inside it
        im[hole["y"][0] : hole["y"][1], hole["x"][0] : hole["x"][1]] = hole["value"]
        right = x >= p["texture_x_start"]                                    # texture, right
        grating = self._grating(p["grating_cycles"], p["grating_angle_deg"])
        im[right] = p["grating_offset"] + p["grating_amplitude"] * grating[right]
        im = np.clip(im + rng.normal(0.0, p["noise_sigma"], (n, n)), 0.0, 1.0)
        return im, p

    def localization_pair(self):
        """Two images with (near-)identical FFT magnitude but different DWT details.

        f2 sits above the level-1 DWT split (size/4 cycles/frame) so it lands in the
        detail bands rather than in LL; f1 sits well below it. The raised-cosine
        crossfade replaces a hard seam whose broadband leakage would otherwise smear
        both spectra and hide the point being made.
        """
        p = self.localization_params
        n = self.size
        f1, f2 = p["f1_cycles"], p["f2_cycles"]
        scale, ramp = p["display_scale"], p["crossfade_width_px"]
        s1, s2 = self._grating(f1), self._grating(f2)
        x = self._grid()[1]
        t = np.clip((x - (n // 2 - ramp / 2)) / ramp, 0.0, 1.0)
        blend = 0.5 - 0.5 * np.cos(np.pi * t)      # 0 on the left, 1 on the right
        split = (1.0 - blend) * s1 + blend * s2
        superp = (s1 + s2) / np.sqrt(2.0)          # matched total AC variance
        to01 = lambda v: 0.5 + 0.5 * v / scale     # one shared affine map -> energies stay comparable
        params = {
            **p,
            "level1_dwt_split_cycles": n // 4,
            "A_split": "f1 on the left, f2 on the right, raised-cosine crossfade between",
            "B_superposed": "(f1 + f2)/sqrt(2) over the whole frame",
        }
        return to01(split), to01(superp), params

    # ------------------------------------------------------------------- building

    def keys(self):
        """All valid keys accepted by build_image(), including the localization pair."""
        return [key for key, _, _ in self._SPECS] + list(self._LOC_LABELS)

    def build_image(self, key: str) -> dict:
        """Build a single named image. See .keys() for the valid image keys."""
        for spec_key, label, method_name in self._SPECS:
            if spec_key == key:
                arr, params = getattr(self, method_name)()
                return self._finalize(label, arr, params)
        if key in self._LOC_LABELS:
            a, b, params = self.localization_pair()
            arr = a if key == "loc_A_split" else b
            return self._finalize(self._LOC_LABELS[key], arr, params)
        raise KeyError(f"unknown image key {key!r}; choices: {', '.join(self.keys())}")

    def build_images(self):
        """Build the six-image core set and the two-image localization pair.

        Returns (images, loc, localization_params), mirroring the layout used by
        fft_vs_wavelet.py: `images` and `loc` are dicts of {label, array, params}.
        """
        images = {key: self.build_image(key) for key, _, _ in self._SPECS}
        loc = {key: self.build_image(key) for key in self._LOC_LABELS}
        localization_params = loc["loc_A_split"]["params"]
        return images, loc, localization_params

    def _finalize(self, label: str, arr: np.ndarray, params: dict) -> dict:
        assert arr.shape == (self.size, self.size)
        arr = np.clip(arr.astype(np.float64), 0.0, 1.0)
        return {"label": label, "array": arr, "params": params}


def save_previews(images: dict, out_dir) -> None:
    """Write each image's array to <out_dir>/<key>.png as an 8-bit grayscale preview."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "save_previews requires matplotlib. Install it with: "
            'pip install "ai-starter-kit[image]"'
        ) from exc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, d in images.items():
        plt.imsave(out_dir / f"{key}.png", d["array"], cmap="gray", vmin=0.0, vmax=1.0)
