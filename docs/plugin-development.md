# CellMatchR plugin design guide

Use this guide to design, implement, review, and package a CellMatchR plugin.
For installation and day-to-day use, see [Work with plugins](usage.md#work-with-plugins).

## Choose the plugin architecture

The current plugin interface adds optional tools to the Slide Scanner converter in Step 2.
A plugin supplies a Qt panel and can use the viewer, read the current slide overview, and
submit named ROIs. CellMatchR handles slide navigation, ROI exports, and the standard
segmentation and analysis workflow. The built-in model picker uses CellMatchR's own model
backends. [Slide tool API](../cellmatchr/slide_tool_api.py)

| Design | Use it for | Example |
|---|---|---|
| Slide tool in the CellMatchR runtime | A review or computation tool that can use the scientific libraries already installed with CellMatchR | Atlas Match uses the existing Qt, napari, NumPy, and SciPy installation to align an atlas and add named regions. |
| Slide tool with a separate prediction worker | A model requiring its own Python packages, accelerator libraries, or weights | A 5-HTT fibre plugin could review and edit traces in CellMatchR and run prediction in a dedicated environment, following the same separation as Micro-SAM2. |

In both designs, the wheel supplies the UI and declares the packages it imports in the
CellMatchR process. A separate prediction worker runs under a Python executable supplied by
the plugin author or selected by the user. The plugin author documents how to provision
that environment, obtain weights or atlas data, and select their paths.

## The wheel contract

- Distribute a pure Python wheel with a compatible Python tag and the layout
  `<package>/` plus its corresponding `.dist-info/` directory. Use portable ASCII filenames
  inside the wheel. Include `__init__.py` in the top-level import package.
- Use a normalized, lowercase, hyphenated plugin ID starting with a letter. The ID matches
  the normalized distribution name. The import package uses underscores where the ID
  uses hyphens. For example, `example-slide-tool` imports as `example_slide_tool`.
- Declare one entry in the `cellmatchr.slide_tools.v1` group. Its name is the plugin ID, and
  its value is a callable in the import package that accepts `SlideToolContext` and returns
  a Qt `QWidget`. Use a unique package name so the manager can load the wheel in a runtime
  that already contains CellMatchR and its dependencies.
- Declare the host Python version and compatible versions of the libraries your UI imports.
  Use plain package requirements. Plugin Manager checks the installed runtime against
  those requirements before accepting or enabling the wheel.
- Keep the wheel to Python source and small resources, within **32 MiB** compressed and
  uncompressed and **4,096 archive entries**. Store native libraries, trained weights,
  research datasets, and atlas libraries in their own locations. Document how users
  obtain and configure those assets.

The manager installs into the user's plugin registry and starts new installs disabled.
The converter discovers enabled plugins for its session and imports a plugin when the
user opens its tool. The running converter can finish with its loaded version while the
user updates or disables the plugin in the launcher. Exit and relaunch the converter to
apply registry changes. A loaded plugin runs with the user's permissions. [Wheel and session implementation](../cellmatchr/plugin_manager.py)

## Slide tool API

| Member | What the plugin receives or supplies |
|---|---|
| `context.viewer` | The napari viewer. Use it to present your overlay, preview, or review layers. |
| `context.get_scene()` | A `SlideScene` snapshot for the current slide section. |
| `scene.key` | The slide path and zero-based scene index. Capture this when starting a job and check it before using the result. |
| `scene.overview` | A read-only image array. Use a copy if processing requires writes. |
| `scene.overview_per_full_yx` | The overview-to-full-resolution scale on each axis, in `(y, x)` order. Multiplying full-resolution pixel coordinates by these ratios puts them in overview units. |
| `scene.full_pixel_um_yx` | Scanner calibration in µm per full-resolution pixel, in `(y, x)` order, or `None` when unavailable. |
| `scene.brightfield` | Whether the Slide Scanner was opened in brightfield mode. |
| `context.add_rois(scene.key, rois)` | Adds a list of `SlideROI` objects to the converter and returns the number added. |

A `SlideROI` has a stable string `id`, a short human-readable `name`, and
`polygon_yx` vertices in overview pixels. Use simple polygons with at least three finite
vertices, entirely within the image bounds. Optional `color` is a normalized RGBA tuple.
Optional `provenance` is a JSON-compatible dictionary. Include the data or model version and
parameters that explain how the ROI was produced. Reusing the same plugin and ROI ID in a
scene leaves the earlier ROI in place. Provide a clear review or replacement workflow when
a fit can change. CellMatchR exports crop and mask filenames alongside geometry and
per-ROI provenance. [ROI validation and export](../cellmatchr/slide_tools.py)

Keep viewer and widget changes on the GUI thread. Do expensive reads, matching, or
prediction in a background task. Implement `on_scene_changed()` and `on_tool_closed()` on your
widget when it owns jobs, layers, or callbacks. Cancel pending work, clear your previews,
and disconnect your callbacks as appropriate. Check both the scene key and any local fit
or job identifier before applying a result.

## Build a minimal plugin

Create this layout in a separate plugin repository.

```text
example-slide-tool/
  pyproject.toml
  example_slide_tool/
    __init__.py
    tool.py
```

The `__init__.py` can be empty. In `pyproject.toml`, use the same project and entry-point
names across releases.

```toml
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "Example-Slide-Tool"
version = "0.1.0"
description = "Add a named centre region to a slide"
requires-python = ">=3.11"
dependencies = ["qtpy>=2.4,<3"]

[project.entry-points."cellmatchr.slide_tools.v1"]
example-slide-tool = "example_slide_tool.tool:create_dock"

[tool.setuptools]
packages = ["example_slide_tool"]
```

Put this factory in `example_slide_tool/tool.py`.

```python
from qtpy.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from cellmatchr.slide_tool_api import SlideROI


def create_dock(context):
    panel = QWidget()
    layout = QVBoxLayout(panel)
    add = QPushButton("Add centre region")
    status = QLabel()
    layout.addWidget(add)
    layout.addWidget(status)

    def add_centre_region():
        scene = context.get_scene()
        height, width = scene.overview.shape[:2]
        if min(height, width) < 4:
            status.setText("The slide overview is too small.")
            return

        top, bottom = height // 4, 3 * height // 4
        left, right = width // 4, 3 * width // 4
        roi = SlideROI(
            id="centre-region",
            name="Centre region",
            polygon_yx=[(top, left), (top, right), (bottom, right), (bottom, left)],
            provenance={"method": "centre_rectangle"},
        )
        added = context.add_rois(scene.key, [roi])
        status.setText("Added centre region." if added else "Centre region is already present.")

    add.clicked.connect(add_centre_region)
    return panel
```

From the plugin repository, run `python -m build --wheel` in a development environment
with the `build` package installed. This example produces
`dist/example_slide_tool-0.1.0-py3-none-any.whl`. Install it through Plugin Manager,
enable it, and open a slide in Step 2. Test the wheel itself in a CellMatchR runtime
that contains the planned host dependencies.

## Run prediction in a separate environment

Use `cellmatchr.plugin_workers.run_worker` for an external prediction task. The host panel
selects the worker Python and collects the input. The worker opens the image, performs
prediction, and writes outputs. The panel displays or exports the results after verifying
that the job still applies to the current section. [Worker implementation](../cellmatchr/plugin_workers.py)

```python
from pathlib import Path

from cellmatchr.plugin_workers import run_worker


# Call from a background task. cancel_event is a threading.Event owned by the panel.
worker = Path(__file__).with_name("predict_worker.py")
result = run_worker(
    worker_python,
    worker,
    {
        "schema": 1,
        "image_path": str(image_path.absolute()),
        "output_dir": str(output_dir.absolute()),
    },
    cancelled=cancel_event.is_set,
)
```

The worker script receives two arguments after its filename. Read the JSON object from
`sys.argv[1]`, write the response JSON object to `sys.argv[2]`, then exit with status zero.
Define and version the request and response fields your plugin needs. Pass absolute paths
for large files such as TIFFs, predictions, traces, or weights. Save outputs to a
plugin-selected directory that persists after the job workspace is cleaned up. A response
for this example could contain `{"schema": 1, "prediction_path": "/path/to/prediction.tif"}`.

The worker runs in isolated Python mode. Install its importable dependencies into the
worker environment and use explicit paths for settings and assets. The host can handle
`WorkerCancelled` and report a failed worker's error in the panel. A plugin that spawns
other processes should manage their lifetime when a job is cancelled.

## Review and release

1. Build the wheel and confirm install, enable, disable, update, restore, and uninstall in
   Plugin Manager. Confirm that you can close and reopen the manager and the viewer dock.
2. Verify on each operating system and CellMatchR version you intend to support. Try a
   representative slide, a scene change during a background job, and a known calibration
   with a non-square image. Check the accepted ROI geometry, crop, mask, and provenance.
3. If the tool uses a worker, test a successful prediction, cancellation, and a missing
   asset or environment. Verify the main app works with the plugin disabled.
4. Publish the wheel with a version, release notes, supported platforms, installation
   steps, and any separate setup instructions for models or atlas data. Test upgrades
   from the previous supported wheel.

## Brief for a coding assistant

Give the assistant this guide, the current CellMatchR checkout, and a description of the
tool you want to build. Fill in the intended inputs and acceptance checks so it can
implement and test the right behaviour.

```text
Purpose and user workflow:
Supported slide types and operating systems:
Plugin ID and name:
Inputs, coordinate system, and required slide calibration:
Review controls and expected exports:
Dependencies already available in CellMatchR:
Separate worker, model weights, and data setup if needed:
Representative test data and expected results:

Implement this as a separate Python package using the CellMatchR slide-tool v1
interface. Follow the wheel contract above. Provide the wheel, setup instructions,
and test results for installation, scene changes, cancellation, and export.
```
