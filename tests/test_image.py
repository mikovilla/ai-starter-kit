import pytest

pytest.importorskip("numpy")

import numpy as np


@pytest.fixture
def generator():
    from ask.image import SyntheticImageGenerator

    return SyntheticImageGenerator()


def test_build_images_returns_core_set_and_localization_pair(generator):
    images, loc, localization_params = generator.build_images()

    assert set(images) == {
        "01_flat_gradient", "02_sharp_edges", "03_smooth_blobs",
        "04_texture_checker", "05_noisy_shapes", "06_mixed_scene",
    }
    assert set(loc) == {"loc_A_split", "loc_B_superposed"}
    assert localization_params["f1_cycles"] == 8

    for d in {**images, **loc}.values():
        assert d["array"].shape == (256, 256)
        assert d["array"].min() >= 0.0 and d["array"].max() <= 1.0


def test_build_image_matches_build_images_for_deterministic_recipe(generator):
    images, _, _ = generator.build_images()
    single = generator.build_image("02_sharp_edges")
    assert np.array_equal(images["02_sharp_edges"]["array"], single["array"])


def test_build_image_matches_build_images_for_randomized_recipe(generator):
    """Individually built randomized images must match the batch build regardless of order."""
    from ask.image import SyntheticImageGenerator

    fresh = SyntheticImageGenerator()
    solo = fresh.build_image("05_noisy_shapes")

    images, _, _ = generator.build_images()
    assert np.array_equal(images["05_noisy_shapes"]["array"], solo["array"])


def test_build_image_unknown_key_raises(generator):
    with pytest.raises(KeyError):
        generator.build_image("nope")


def test_keys_lists_all_valid_build_image_targets(generator):
    keys = generator.keys()
    assert "loc_A_split" in keys
    assert "01_flat_gradient" in keys
    assert len(keys) == 8


def test_constructor_params_override_defaults():
    from ask.image import SyntheticImageGenerator

    default = SyntheticImageGenerator().build_image("02_sharp_edges")
    custom = SyntheticImageGenerator(
        sharp_edges_params={"background": 0.5}
    ).build_image("02_sharp_edges")

    assert custom["params"]["background"] == 0.5
    assert not np.array_equal(default["array"], custom["array"])
    # Overriding one field leaves the rest of the recipe's defaults intact.
    assert custom["params"]["square"] == default["params"]["square"]


def test_same_seed_is_reproducible_across_instances():
    from ask.image import SyntheticImageGenerator

    a = SyntheticImageGenerator(seed=1).build_image("03_smooth_blobs")
    b = SyntheticImageGenerator(seed=1).build_image("03_smooth_blobs")
    c = SyntheticImageGenerator(seed=2).build_image("03_smooth_blobs")

    assert np.array_equal(a["array"], b["array"])
    assert not np.array_equal(a["array"], c["array"])


def test_save_previews_writes_one_png_per_image(tmp_path, generator):
    pytest.importorskip("matplotlib")
    from ask.image import save_previews

    images, _, _ = generator.build_images()
    save_previews(images, tmp_path)

    for key in images:
        assert (tmp_path / f"{key}.png").exists()
