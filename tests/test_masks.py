import numpy as np
import pytest

from clevr_hans import masks


def random_masks():
    rng = np.random.default_rng(0)
    yield np.zeros((32, 48), bool)
    yield np.ones((32, 48), bool)
    for _ in range(30):
        m = np.zeros((40, 60), bool)
        y, x = rng.integers(0, 40), rng.integers(0, 60)
        m[y:y + rng.integers(1, 30), x:x + rng.integers(1, 40)] = True
        m ^= rng.random(m.shape) < 0.02
        yield m


@pytest.mark.parametrize("mask", list(random_masks()))
def test_roundtrip(mask):
    rle = masks.encode(mask)
    assert rle["size"] == list(mask.shape)
    assert np.array_equal(masks.decode(rle), mask)


@pytest.mark.parametrize("mask", list(random_masks()))
def test_matches_pycocotools(mask):
    coco = pytest.importorskip("pycocotools.mask")
    expected = coco.encode(np.asfortranarray(mask.astype(np.uint8)))
    assert masks.encode(mask)["counts"] == expected["counts"].decode()


def test_bbox():
    m = np.zeros((10, 10), bool)
    m[2:5, 3:9] = True
    assert masks.bbox(m) == [3, 2, 6, 3]
    assert masks.bbox(np.zeros((4, 4), bool)) == [0, 0, 0, 0]
