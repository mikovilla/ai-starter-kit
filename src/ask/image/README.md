# ask.image

Synthetic grayscale test-image generation, reproducible from a fixed seed. Built on numpy (and matplotlib, only for writing PNG previews).

```bash
pip install ai-starter-kit
```

`SyntheticImageGenerator` and `save_previews` additionally need numpy and matplotlib, which ship as an optional extra:

```bash
pip install "ai-starter-kit[image]"
```

## Usage

`SyntheticImageGenerator` builds a six-image complexity gradient (flat, sharp-edged, smooth, textured, noisy, mixed) plus a two-image localization pair used to demonstrate that FFT magnitude alone can hide differences a wavelet transform would catch:

```python
from ask.image import SyntheticImageGenerator

gen = SyntheticImageGenerator()  # size=256, seed=20260808 by default

images, loc, localization_params = gen.build_images()

print(images["02_sharp_edges"]["label"])   # "Sharp edges, low texture"
images["02_sharp_edges"]["array"].shape    # (256, 256), values in [0, 1]
images["02_sharp_edges"]["params"]         # the exact recipe used to build it
```

Build a single image instead of the whole set:

```python
sharp = gen.build_image("02_sharp_edges")   # {"label", "array", "params"}
gen.keys()                                  # every valid key, including "loc_A_split" / "loc_B_superposed"
```

Save the results as 8-bit grayscale PNGs:

```python
from ask.image import save_previews

save_previews({**images, **loc}, out_dir="images")
```

## Reproducibility

Randomized recipes (`smooth_blobs`, `noisy_shapes`, `mixed_scene`) each draw from their own substream of the constructor's `seed`, derived via `numpy.random.SeedSequence`. That means building one image on its own (`gen.build_image("03_smooth_blobs")`) always gives the same array as building it as part of the full set via `build_images()` - regardless of call order or how many other images were built first.

## Configuring the recipes

Every hardcoded number or string from the original script (box coordinates, disc radii, noise levels, blob counts, grating frequencies, ...) lives in a per-recipe parameter dict, passed to the constructor and merged over the defaults - so you only need to specify the fields you want to change:

```python
gen = SyntheticImageGenerator(
    seed=1,
    sharp_edges_params={"background": 0.2, "disc": {"radius": 60}},
    smooth_blobs_params={"n_blobs": 12},
)
```

| Constructor argument | Recipe method | Controls |
|---|---|---|
| `sharp_edges_params` | `sharp_edges()` | Background level, and the square/rectangle/disc/bars/diagonal placed on top of it. |
| `smooth_blobs_params` | `smooth_blobs()` | Number of Gaussian blobs, their placement margin, sigma range, and amplitude range. |
| `texture_checker_params` | `texture_checker()` | Checkerboard square size in pixels. |
| `noisy_shapes_params` | `noisy_shapes()` | Background level, the three discs and one bar drawn on it, and the additive noise sigma. |
| `mixed_scene_params` | `mixed_scene()` | The smooth/hard-edged/textured thirds: blob placement, hard block and hole, grating frequency/angle/amplitude, and noise sigma. |
| `localization_params` | `localization_pair()` | The two grating frequencies, display scale, and crossfade width for the FFT/DWT localization pair. |

`size` (default `256`, must be a power of 2 for exact subband splits) and `seed` (default `20260808`) are constructor arguments too, not tied to any one recipe.

### Methods

| Method | Description |
|---|---|
| `build_images()` | Builds the full six-image core set and the localization pair. Returns `(images, loc, localization_params)`. |
| `build_image(key)` | Builds one named image. Returns `{"label", "array", "params"}`. See `.keys()` for valid keys. |
| `keys()` | All valid keys accepted by `build_image()`. |
| `flat_gradient()`, `sharp_edges()`, `smooth_blobs()`, `texture_checker()`, `noisy_shapes()`, `mixed_scene()` | Each recipe on its own, returning `(array, params)`. |
| `localization_pair()` | Returns `(split_array, superposed_array, params)` for the FFT/DWT localization pair. |

`save_previews(images, out_dir)` is a module-level function (not a method) since it's an I/O step, not part of the generation itself - it accepts any `{key: {"array": ..., ...}}` mapping, such as `images`, `loc`, or the two merged together.
