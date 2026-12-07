# CellMatchR

<img src="CellMatchr_Logo.png" width="120" alt="CellMatchR logo" />

Segment cells in microscopy images, review predictions, and measure
colocalization. CellMatchR supports Cellpose-SAM, Micro-SAM, micro-SAM2, and StarDist.

**New here?** The [full user guide](docs/usage.md) has detailed setup
instructions, every workflow step, and answers to common questions.

## Install and launch

Already installed CellMatchR? Go to [Upgrade CellMatchR](#upgrade-cellmatchr).

Allow **around 20 minutes for first-time setup**. A slower connection or
computer can take longer. Fresh setup prepares the four default Model
Selection Wizard models. micro-SAM2 sets up a separate Python environment and
can take 10 minutes or longer on its own.

Leave the terminal open. Setup shows the current stage, elapsed time, and
download progress and speed when available. On Windows, the detected GPU
name is part of the core check. Optional model preparation follows it.
During model preparation,
press **Ctrl+K** to skip the current optional model and continue. **Ctrl+C**
stops setup. You can retry skipped or unavailable models from Step 3 under
**Additional Pretrained Model Downloads**.

At the end of setup, Explorer hides the macOS app bundles and `run-linux.sh`. Finder and
Linux file managers that support `.hidden` hide the other platforms’
launchers. The files stay in place for Git updates.

First, open a command window: **Terminal** on macOS (press **⌘ Space**, type
`Terminal`, press Return), **PowerShell** on Windows (search for it in Start),
or your Linux **Terminal** app. Type the commands below in that window, one
line at a time. **First, check whether Git is installed:**

```bash
git --version
```

If you see a version number, continue. If Git is not found,
[install Git](https://git-scm.com/downloads), reopen the command window, and
check again. Next, go to your Desktop using the line for your system.

**macOS or Linux:**

```bash
cd ~/Desktop
```

**Windows PowerShell:**

```powershell
cd ([Environment]::GetFolderPath('Desktop'))
```

If your Linux Desktop is elsewhere, right-click it in your file manager and
choose **Open in Terminal**.

The clone command below creates the app folder on your **Desktop by default**.
To put it somewhere else, replace the Desktop `cd` command above with the
path to an existing folder (for example, `cd ~/Documents` on macOS/Linux or
`cd "D:\Apps"` on Windows). Then clone CellMatchR and enter its folder:

```bash
git clone https://github.com/szhang99-bu/CellMatchR.git CellMatchR-app
cd CellMatchR-app
```

Cloning with Git allows later updates with `git pull`. If you use
**Code → Download ZIP**, extract it before setup and download a fresh ZIP for
each upgrade. [ZIP upgrade instructions](docs/usage.md#update-a-zip-installation)

### Windows

Use 64-bit Windows on an x64 Intel or AMD processor. Setup installs its own
Python environment, so you can start with just Git.

1. Open the `CellMatchR-app` folder on your Desktop (or at the location you
   chose) and double-click **`setup-windows.cmd`**. Wait for **Setup complete**.
2. In the same folder, double-click **Launch CellMatchR (Windows)**.
   You can also double-click **`run-windows.cmd`**.

### macOS

1. In **Terminal**, check for Conda by typing `conda --version`. A version
   number means it is installed. If Terminal says `command not found`, install
   [Miniforge for your Mac](https://github.com/conda-forge/miniforge#macos-pkg-installers),
   choose shell initialization during setup, then close and reopen Terminal.
   Run `conda --version` again.
2. Make sure Terminal is in the **CellMatchR-app folder**: `ls environment.yml`
   should print `environment.yml`. Then run setup:

   ```bash
   bash scripts/setup_unix.sh
   ```

   If the file is not found, type `cd ` (with a space), drag the app
   folder from Finder into Terminal, press Return, and retry.
3. Open `CellMatchR-app` on your Desktop (or at the location you chose) and
   double-click the app that matches your macOS version.
   - **macOS 27 or later** — `CellMatchR (macOS 27+).app`
   - **macOS 26 or earlier** — `CellMatchR (macOS 26 and earlier).app`

### Linux

1. In Terminal, run `conda --version`. If it is not found, install
   [Miniforge](https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl),
   choose shell initialization, reopen Terminal, and check again.
2. In Bash, from the app folder (`ls environment.yml` should find the file),
   run setup to create the environment and add CellMatchR to your app menu:

   ```bash
   bash scripts/setup_unix.sh
   ```

3. Open **CellMatchR (Linux)** from your app menu. For a terminal launch, run
   `bash run-linux.sh`.

## Upgrade CellMatchR

**Every upgrade has two parts: pull the new code, then update the app
environment.** `git pull` does not install new Python packages or update
existing ones. Do both parts even if you have updated CellMatchR before.
[Upgrading a ZIP copy](docs/usage.md#update-a-zip-installation)

Let any running analysis or training finish, then close CellMatchR. Open the
same Terminal or PowerShell app used for installation. Go to your **existing**
CellMatchR-app folder; do not clone a second copy. These commands use the
default Desktop location. If you installed elsewhere or your Desktop is stored
in a different location, use the actual path to your app folder. On macOS,
you can type `cd ` (with a space), drag that folder from Finder into Terminal,
and press Return.

**macOS or Linux Terminal:**

```bash
cd ~/Desktop/CellMatchR-app
git status --short --branch
```

**Windows PowerShell:**

```powershell
cd (Join-Path ([Environment]::GetFolderPath('Desktop')) 'CellMatchR-app')
git status --short --branch
```

For the standard release, the first line should show the `main` branch.
If you see a different branch or files listed below the branch line, check the
[update guide](docs/usage.md#update-an-existing-git-installation) before pulling.
Then run this in the same window:

```bash
git pull --ff-only
```

**Next, refresh the environment using the updated setup files:**

- **Windows:** Double-click `setup-windows.cmd` in the updated app folder and
  wait for **Setup complete**. If you set up a custom runtime or chose CPU-only
  setup, [repeat those settings](docs/usage.md#windows-setup).
- **macOS or Linux:** In Terminal, still in the app folder, run:

  ```bash
  bash scripts/setup_unix.sh --update
  ```

  The update uses the saved environment path. For a custom path from an older
  installation, set `CELLMATCHR_MACOS_ENV` or `CELLMATCHR_LINUX_ENV` first.

Wait for the environment update to finish, then reopen CellMatchR. Keep
project outputs and shared trained models outside the app folder so they stay
available across upgrades. [Troubleshooting](docs/usage.md#troubleshooting-by-symptom)

## Run your first project

1. **Create a project** and choose an output folder.
2. **Select images.** Use **Confocal** to read images directly. Use **Slide scanner**
   to draw and name regions in a VSI, Leica slide-scanner LIF, TIFF, or BigTIFF.
3. **Segment** the channels you want to measure. Choose **micro-SAM2** to try
   the newer models. For Nissl, use **Brightfield stain** and start with
   `hvit_b_cells`. Fresh setup prepares this default model, and the first run
   fetches any missing weights. On an Intel Mac, choose Micro-SAM or Cellpose-SAM.
   [Model guide](docs/usage.md#step-3-segment-cells)
4. In **Review Segmentation**, use **Bulk Review** to correct whole images,
   then **Individual Object Review** for per-cell decisions. Press **H** in
   the bulk editor to toggle predictions, or hold **Z** in the ROI Verifier
   to hide outlines until you release it. [Review guide](docs/usage.md#step-4-correct-and-validate-predictions)
5. Run **Analysis** to create object tables and an Excel workbook. Follow
   progress in the log below the run controls.

For detailed instructions on file formats, model choices, retraining, and
troubleshooting, see the [user guide](docs/usage.md).

## Process several image folders

Set up segmentation and analysis on a representative project. Open **Large
Batch Processing** near the bottom of the sidebar, add image folders, and
select any folder-specific ROI masks. For slide scans, use TIFFs exported in
Step 2. Check your filters on representative images from each group when
staining or imaging settings differ.

Click **Run Batch** to segment and analyze each folder using the current
project’s settings. Each run saves separate results and a log under
`Large_Batch_Processing/` in that project. [Batch processing guide](docs/usage.md#large-batch-processing)

## Retrain a model

1. In **Step 4**, save your mask corrections: erase false predictions and draw
   missed cells. Individual cell verification is optional when training on all
   cells left in the corrected mask. Complete it if you want to train only
   selected cell labels such as YES or NO.
2. Open **Step 6: Retrain Models**. Choose the corrected run and one channel,
   the model family, starting weights, a name for the new model, and a training
   preset. Leave cell labels unselected to use all kept cells, or check multiple
   labels from completed cell reviews for a specialized model. You can add images
   from other projects and exclude images from this run.
3. Choose how to check the result. **Reserve one whole image** is recommended
   when you have at least two corrected images. Click **Start Retraining**, then
   compare the saved before/after report with the corrected masks.

The new model is saved separately in the shared CellMatchR model library and
can be selected for later training or segmentation in any project. See the
[detailed Step 6 guide](docs/usage.md#step-6-retrain-a-model) for every control,
advanced setting, validation choice, and result.

## CellMatchR plugins

Open **Plugin Manager…** near the bottom of the left sidebar. Choose **Install…**, select a trusted
`.whl` file, then select the plugin and click **Enable**. In Step 2, open the Slide Scanner
converter. Select the plugin under **ROI Editor** and click **Open tool**. You can change plugin
settings during a run. The next Slide Scanner window will use the new settings, and work
already in progress can finish.

Select an installed plugin to disable it, install a newer wheel with **Update…**, restore
its previous version, or uninstall it. CellMatchR manages the plugin files for your user
account and leaves projects, outputs, and separately stored models and atlas data in place.
Only install releases from people you trust. An enabled plugin can run Python code when opened.

### Create a slide tool

Package a pure Python wheel containing one named package and one entry point. For example,
a wheel called `my_slide_tool-1.0.0-py3-none-any.whl` uses the `my_slide_tool` package and
declares the following in its `pyproject.toml`.

```toml
[project.entry-points."cellmatchr.slide_tools.v1"]
my-slide-tool = "my_slide_tool.tool:create_dock"
```

The factory receives a `cellmatchr.slide_tool_api.SlideToolContext` and returns a Qt widget.
Use `context.viewer` for layers and controls and `context.get_scene()` for the read-only
overview, its scene key and scale, and the scanner calibration when available. Submit
`SlideROI` objects with `context.add_rois(scene.key, rois)`. Supply polygons in overview
pixel coordinates in `(y, x)` order, stable IDs, and optional JSON-compatible provenance.
CellMatchR handles ROI names, full-resolution export, and the provenance sidecar.
The widget can implement `on_scene_changed()` and `on_tool_closed()` to clear previews
or cancel pending work. Capture the scene key when starting a job and discard stale results.

Declare the host libraries your widget imports, such as `qtpy` or `numpy`, in the wheel
metadata. Plugin Manager checks them against the installed CellMatchR runtime. To distribute
a tool, build its wheel with `python -m build --wheel`, then test that exact wheel in Plugin
Manager on the platforms you support. Keep models, atlas data, and other large assets outside
the wheel. For a working example, Atlas Match uses this interface to add user-checked,
named marmoset atlas regions to the slide converter. It runs inside the CellMatchR
environment and uses the installed napari and scientific libraries.

### Run prediction in a separate environment

A plugin can define its own review UI and run inference with a separately provisioned Python
environment. For example, a future 5-HTT fibre plugin could display traces over a scan, offer
its own tracing and review controls, and run its predictor in a dedicated Python
environment, as CellMatchR does for Micro-SAM2. It could use CellMatchR for slide navigation
and ROI export. Provision and select that worker environment separately.

Call `cellmatchr.plugin_workers.run_worker(python, script, request, cancelled=...)` off
the GUI thread. Pass the worker environment's Python executable, a Python script and a JSON
object. The script receives the request and response file paths as its first two arguments.
For large inputs and outputs, put absolute image and mask paths in those JSON objects.
The worker should finish writing results before it exits. Return to the UI thread to show
the result and check the scene key again before drawing or exporting. This interface is
available to plugins. The built-in segmentation model picker uses the models shipped with
CellMatchR.
