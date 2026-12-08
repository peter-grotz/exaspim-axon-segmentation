"""ExaspimAsset: a processed asset root, or the fused image itself for older fusion assets."""

from exaspim_axon_segmentation.io import ExaspimAsset
from exaspim_axon_segmentation.io.asset import FUSED_PATH


def test_processed_asset_root_is_unchanged():
    a = ExaspimAsset("s3://aind-open-data/exaSPIM_851474_2026-07-10_15-23-22_processed_2026-07-21_13-59-36/")
    assert a.name == "exaSPIM_851474_2026-07-10_15-23-22_processed_2026-07-21_13-59-36"
    assert a.subject_id == "851474"
    assert a.meta_root == a.root
    assert a.asset_root == a.root.rstrip("/")
    assert not a._is_image
    assert FUSED_PATH == "fusion/fused.zarr"


def test_fused_image_as_root():
    root = "s3://aind-open-data/exaSPIM_709222_2024-12-19_13-57-20_fusion_2025-02-01_07-17-44/fused-denoised.zarr"
    a = ExaspimAsset(root)
    assert a._is_image
    assert a.name == "exaSPIM_709222_2024-12-19_13-57-20_fusion_2025-02-01_07-17-44"
    assert a.subject_id == "709222"
    assert a.asset_root == "s3://aind-open-data/exaSPIM_709222_2024-12-19_13-57-20_fusion_2025-02-01_07-17-44"
    assert a.meta_root == a.asset_root
    assert ExaspimAsset(root + "/").name == a.name
    # predictions record `root`; rebuilding the asset from it must give the same image
    b = ExaspimAsset.from_provenance({"asset": a.root})
    assert b.root == root and b.subject_id == "709222"
    assert ExaspimAsset(root, annotation_root="s3://x/other").meta_root == "s3://x/other"
