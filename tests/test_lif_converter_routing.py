"""Slide converter routing and ROI export checks without a running viewer."""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile

from cellmatchr.roi_mask_matching import roi_mask_files, roi_match_candidates
from cellmatchr.slide_roi_preview import slide_crop_mask, slide_crop_xywh, slide_outline, slide_roi_for_sample


def _scene(name, *, mosaic=1, scanner=False):
    return SimpleNamespace(
        name=name,
        dims=SimpleNamespace(x=100, y=80, m=mosaic),
        channels=2,
        nz=1,
        settings={} if scanner else {"ScanMode": "confocal"},
    )


class LifConverterRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The converter's napari/slideio imports are for the interactive UI.
        # These tests exercise only its metadata routing and never start Qt.
        with patch.dict(sys.modules, {
            "napari": SimpleNamespace(Viewer=object),
            "slideio": SimpleNamespace(),
        }):
            cls.converter = importlib.import_module("cellmatchr.vsi_converter")

    def _open(self, images):
        fake_lif = SimpleNamespace(get_iter_image=lambda: iter(images))
        with patch("readlif.reader.LifFile", return_value=fake_lif):
            return self.converter._LifSlide("example.lif")

    def test_confocal_lif_is_rejected_with_direct_read_guidance(self):
        images = [_scene("acquisition 1"), _scene("acquisition 2")]
        with self.assertRaisesRegex(ValueError, "Confocal direct-read in Step 2"):
            self._open(images)

    def test_mixed_lif_exposes_only_stitched_scanner_scene(self):
        images = [
            _scene("confocal acquisition"),
            _scene("raw tile", mosaic=40, scanner=True),
            _scene("merged slide", scanner=True),
        ]
        slide = self._open(images)
        self.assertEqual(slide.num_scenes, 1)
        self.assertEqual(slide.get_scene(0).name, "merged slide")

    def test_raw_mosaic_without_merged_image_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no stitched image"):
            self._open([_scene("raw tile", mosaic=40, scanner=True)])

    def test_brightfield_rgb_is_one_natural_color_layer(self):
        app = self.converter.VSINapariROIApp.__new__(self.converter.VSINapariROIApp)
        app.brightfield = True
        app.overview = np.full((12, 16, 3), (12, 57, 93), dtype=np.uint8)
        images = []
        app.viewer = SimpleNamespace(layers=[], add_image=lambda pixels, **kwargs: images.append((pixels, kwargs)))
        app._add_overview_layers()
        self.assertEqual(len(images), 1)
        self.assertTrue(images[0][1]["rgb"])
        np.testing.assert_array_equal(images[0][0], app.overview)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stain.tif"
            self.converter.write_multichannel_tiff(path, app.overview, brightfield=True)
            with tifffile.TiffFile(path) as file:
                self.assertEqual(file.series[0].axes, "YXS")
                np.testing.assert_array_equal(file.asarray(), app.overview)

    def test_ndpi_routes_the_tissue_scene_to_brightfield_roi_export(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        source = root / "brightfield.NDPI"
        tissue = np.random.default_rng(1).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        # Use a BigTIFF header so this fixture can carry NDPI tags without
        # encoding Hamamatsu's nonstandard classic TIFF offsets.
        with tifffile.TiffWriter(source, bigtiff=True) as writer:
            for pixels, magnification in (
                (tissue, 40.0),
                (tissue[:16, :20], -1.0),
                (tissue[:8, :10, 0], -2.0),
            ):
                writer.write(pixels, metadata=None, extratags=[(65421, "d", 1, magnification, False)])

        app = self.converter.VSINapariROIApp(str(source), str(root / "output"), brightfield=True)
        with patch.object(tifffile.TiffFile, "is_ndpi", True, create=True):
            app.open_slide()
        self.addCleanup(app.slide.close)
        self.assertEqual(app.total_scenes, 1)
        app.load_scene(0)
        np.testing.assert_array_equal(app.overview, tissue)
        app.shapes = SimpleNamespace(data=[np.array([[8, 4], [8, 14], [17, 14], [17, 4]])])
        app.roi_names = ["tissue"]
        masks = app.save_all_roi_masks_to_disk()
        self.assertTrue(Path(masks[0]["mask_path"]).is_file())
        crops = app.export_all_rois_fullres()
        np.testing.assert_array_equal(tifffile.imread(crops[0]["tiff_path"]), tissue[8:18, 4:15])

    def test_slide_picker_lists_ndpi_in_default_and_dedicated_filters(self):
        with patch.object(self.converter, "QFileDialog") as dialog:
            dialog.return_value.exec_.return_value = False
            self.converter.pick_vsi_file(".")
        filters, = dialog.return_value.setNameFilter.call_args.args
        self.assertIn("*.ndpi *.NDPI", filters.split(";;")[0])
        self.assertIn("Hamamatsu NDPI (*.ndpi *.NDPI)", filters)

    def test_hand_drawn_mask_uses_crop_pixels_and_preserves_plugin_export(self):
        from skimage.draw import polygon2mask

        with tempfile.TemporaryDirectory() as directory:
            app = self.converter.VSINapariROIApp("scan.vsi", directory)
            image = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64)
            def read_block(rect):
                x, y, w, h = rect
                return image[y:y+h, x:x+w]

            app.scene = SimpleNamespace(size=(64, 48), read_block=read_block)
            app.overview = image[::4, ::4]
            app.scale_overview_per_full = .25
            app._overview_metadata = {"overview_size_wh": [16, 12], "full_size_wh": [64, 48],
                                      "scale_overview_per_full": .25}
            polygon = np.array([[1.75, 2.375], [3.25, 12.125], [9, 12.125],
                                [9, 6], [5.75, 6], [7.5, 3.25]])
            app._slide_tools = object()
            app.shapes = SimpleNamespace(data=[polygon, polygon], features={
                "cellmatchr_plugin_roi": ['{"plugin":"example","id":"1"}', ""]})
            app.roi_names = ["plugin", "manual"]
            masks = app.save_all_roi_masks_to_disk()
            exports = app.export_all_rois_fullres()
            self.assertTrue(masks[0]["mask_path"].endswith("_mask_overview.tif"))
            folder = Path(app.mask_dir)
            self.assertEqual(len(list(folder.glob("*_mask_overview.tif"))), 2)
            self.assertEqual(len(list(folder.glob("*_mask_fullres.tif"))), 1)
            self.assertEqual(len(roi_mask_files(folder)), 2)
            crop = Path(exports[1]["tiff_path"])
            self.assertEqual(exports[1]["crop_xywh"], [8, 4, 45, 33])
            np.testing.assert_array_equal(tifffile.imread(crop), image[4:37, 8:53])
            path = slide_roi_for_sample(crop.stem, source=crop)
            self.assertEqual(path, masks[1]["mask_path"])
            expected = polygon2mask((33, 45), polygon * 4 - (4, 8))
            self.assertEqual(slide_crop_xywh(path, expected.shape), (8, 4, 45, 33))
            self.assertIsNone(slide_crop_xywh(path, (45, 33)))
            np.testing.assert_array_equal(tifffile.imread(path), expected.astype(np.uint8) * 255)
            with patch("cellmatchr.slide_roi_preview.read_tiff", side_effect=AssertionError):
                self.assertTrue(slide_outline(path, (23, 17)).any())
            # New exports carry the native bounds independently of the older overview metadata.
            next(Path(directory).glob("intermediate_files/*_overview_meta.json")).unlink()
            self.assertEqual(slide_crop_xywh(path, expected.shape), (8, 4, 45, 33))
            next(folder.glob("*_manual_overview.geojson")).unlink()
            self.assertIsNone(slide_crop_xywh(path, expected.shape))
            mask, alignment = slide_crop_mask(path, expected.shape)
            self.assertEqual(alignment, "full-resolution mask")
            np.testing.assert_array_equal(mask, expected)
            with self.assertRaisesRegex(ValueError, "does not match crop"):
                slide_crop_mask(path, (34, 45))

    def test_native_mask_across_strips_and_clipped_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.tif"
            polygon = np.array([[-3, -2], [-3, 2080], [2079, -2]])
            self.converter.write_fullres_roi_mask(path, polygon, 1, (0, 0, 2050, 2050))
            with tifffile.TiffFile(path) as tif:
                self.assertGreater(len(tif.pages[0].dataoffsets), 1)
                pixels = tif.asarray()
            y, x = np.ogrid[:2050, :2050]
            np.testing.assert_array_equal(pixels > 0, y + x <= 2077)

    def test_same_stem_scanner_sources_keep_earlier_exports_and_pair_new_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            variants = ["abc.vsi", "ABC.lif"]
            saved = []
            for index, filename in enumerate(variants):
                source = root / str(index) / filename
                app = self.converter.VSINapariROIApp(str(source), directory)
                polygon = np.array([[1, 1], [6, 1], [6, 5], [1, 5]])
                app.shapes = SimpleNamespace(data=[polygon])
                app.overview = np.zeros((8, 8), dtype=np.uint8)
                app.scale_overview_per_full = 1.0
                app.roi_names = ["region"]
                app._overview_metadata = {"vsi_path": str(source)}
                app._roi_bbox_full_from_polygon = lambda _polygon: (0, 0, 8, 8)
                app.scene = SimpleNamespace(read_block=lambda _rectangle:
                                             np.full((8, 8), index + 1, np.uint16))
                masks = app.save_all_roi_masks_to_disk()
                exports = app.export_all_rois_fullres()
                export = Path(exports[0]["tiff_path"])
                saved.append((export, Path(masks[0]["mask_path"])))

            self.assertEqual(saved[0][0].name, "abc_slice01_roi01_FULLRES_region.tif")
            self.assertNotEqual(saved[0][0].name.casefold(), saved[1][0].name.casefold())
            (saved[0][1].parent / ("._" + saved[0][1].name)).touch()
            candidates = roi_mask_files(str(saved[0][1].parent))
            self.assertEqual(len(candidates), 2)
            for index, (export, mask) in enumerate(saved):
                selected, choices = roi_match_candidates(export.stem, candidates)
                self.assertEqual(Path(selected), mask)
                self.assertEqual(choices, [])
                self.assertEqual(int(tifffile.imread(export)[0, 0]), index + 1)
            self.assertEqual(len(list((root / "intermediate_files").glob("*_overview_meta.json"))), 2)

    def test_return_picker_lists_saved_crops_and_ignores_noncrop_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(self.converter.saved_roi_exports(root), [])
            exports = root / "exports"
            exports.mkdir()
            for name in ("slide_slice02_roi01_FULLRES_right V1.tif",
                         "slide_slice01_roi02_FULLRES_left V1.TIFF",
                         "DEBUG_slide_slice01_roi01_FULLRES_trial.tif",
                         "slide_slice01_roi01_mask_overview.tif"):
                tifffile.imwrite(exports / name, np.ones((4, 4), np.uint8))
            (exports / "slide_slice03_roi01_FULLRES_interrupted.tif").touch()
            (exports / "._slide_slice01_roi02_FULLRES_left V1.TIFF").write_bytes(b"\x00\x05\x16\x07")
            saved = self.converter.saved_roi_exports(root)
            self.assertEqual([(scene, name) for _, scene, _, name, _ in saved],
                             [(1, "left V1"), (2, "right V1")])


if __name__ == "__main__":
    unittest.main()
