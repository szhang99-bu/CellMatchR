# CellMatchR user guide

CellMatchR turns microscopy images into cell masks, lets you correct and review
them, produces measurements, and can fine-tune models from reviewed examples.
The [README](../README.md) is the short installation guide; this page explains
the full workflow and answers common questions.

## Contents

- [Install, launch, and update](#install-launch-and-update)
  - [Update a Git installation](#update-an-existing-git-installation)
  - [Update a ZIP installation](#update-a-zip-installation)
- [Choose the right input](#choose-the-right-input)
- [Step 1: Create or open a project](#step-1-create-or-open-a-project)
- [Step 2: Select images and regions](#step-2-select-images-and-regions)
- [Work with plugins](#work-with-plugins)
- [Step 3: Segment cells](#step-3-segment-cells)
- [Step 4: Correct and validate predictions](#step-4-correct-and-validate-predictions)
- [Step 5: Analyze results](#step-5-analyze-results)
  - [Measurement reference](#measurement-reference)
- [Step 6: Retrain a model](#step-6-retrain-a-model)
- [Large Batch Processing](#large-batch-processing)
- [Understand files and outputs](#understand-files-and-outputs)
- [Frequently asked questions](#frequently-asked-questions)
- [Troubleshooting by symptom](#troubleshooting-by-symptom)
- [Command-line reference](#command-line-reference)

## Install, launch, and update

### Where to type the commands

| Computer | Open a command window |
|---|---|
| macOS | Press **⌘ Space**, type **Terminal**, then press Return. |
| Windows | Open **Start**, type **PowerShell**, and open it. |
| Linux | Open the **Terminal** app from your applications menu. |

Type each line in a code block into that window and press Return or Enter.
The command window shows where you are and prints results or errors. You do
not type the word `bash` above a code block.

### Get an updateable copy of CellMatchR

The first command to run in your command window is:

```bash
git --version
```

If it prints a version number, Git is ready. If Git is not found,
[install Git](https://git-scm.com/downloads), reopen the command window, and
run `git --version` again. Then move to your Desktop using the command for
your system:

**macOS or Linux Terminal:**

```bash
cd ~/Desktop
```

**Windows PowerShell:**

```powershell
cd ([Environment]::GetFolderPath('Desktop'))
```

The Windows command finds your actual Desktop location, including a Desktop
redirected to OneDrive. If `cd ~/Desktop` says the folder does not exist on
Linux, open your Desktop in the file manager and choose **Open in Terminal**
there.

The clone command below creates the app folder on your **Desktop by default**.
To put it somewhere else, replace the Desktop `cd` command above with the
path to an existing folder. For example, use `cd ~/Documents` on macOS/Linux
or `cd "D:\Apps"` in Windows PowerShell. Keep quotes around a path that
contains spaces. Now clone the repository and enter its folder:

```bash
git clone https://github.com/szhang99-bu/CellMatchR.git CellMatchR-app
cd CellMatchR-app
```

`git clone` creates **CellMatchR-app** on your Desktop by default, or in the
other folder you chose; the last `cd` enters it. You can open that folder in
Finder or File Explorer. The app folder has a different location from the
shared model library at `~/CellMatchR/Models`, so trained models stay outside the Git
checkout. Cloning retains Git history, allowing later updates with `git pull`.

**Already have an app folder?** Do not clone it again. Open a command
window and enter that existing folder instead:

- **macOS:** Type `cd ` including the space, drag the CellMatchR app folder from
  Finder onto the Terminal window, then press Return. Finder inserts its full
  path, including spaces in folder names.
- **Windows:** Open the CellMatchR app folder in File Explorer. Click the address
  bar, type `powershell`, and press Enter. PowerShell opens in that folder.
- **Linux:** Use your file manager's **Open in Terminal** option for the
  app folder, or run `cd /full/path/to/CellMatchR-app` in Terminal.

To confirm you are in the right folder, type `pwd`, then `ls environment.yml`.
The first command prints your current location; the second should list the
`environment.yml` file. If you see *file not found*, enter the CellMatchR
app folder and try again. Run environment commands only after this check.

**Code → Download ZIP** works if Git is unavailable, but a ZIP cannot use
`git pull`. Extract the ZIP before setup and keep project outputs outside the
app folder. [Update a ZIP installation](#update-a-zip-installation)

### Windows setup

Use 64-bit Windows on an x64 Intel or AMD processor. Setup was verified on
Windows 11. It downloads and installs the app's micromamba and Python
environment.

1. Open the `CellMatchR-app` folder on your Desktop (or at the location you
   chose) in File Explorer.
2. Double-click `setup-windows.cmd` and wait for **Setup complete**. Setup
   creates the runtime at `%SystemDrive%\CellMatchR` (usually `C:\CellMatchR`)
   and puts the launcher shortcut inside the app folder.
3. In the app folder, double-click **Launch CellMatchR (Windows)**. You can
   also double-click `run-windows.cmd`.

Setup creates and checks the package cache before downloading anything.
For the default runtime, the cache is `C:\CellMatchR\pkgs` on a typical
Windows installation. For a deeply nested custom runtime, setup tries a
shorter private cache. The selected locations are listed in `setup-paths.txt`
inside the runtime folder. The installer also prints the path to its full log
in `%TEMP%`.

Setup checks whether Windows long paths are enabled. If they are off,
approve the Windows administrator prompt so setup can enable them. If you
decline the prompt or a managed PC blocks the change, setup continues with
the short package cache. If a path-length error persists after enabling
long paths, restart Windows and rerun setup.

For a custom runtime, set the absolute folder path in PowerShell before
running `.\setup-windows.cmd`. The shortcut created by setup saves that path.
Set the variable again if you launch directly with `.\run-windows.cmd` or rerun setup:

```powershell
$env:CELLMATCHR_WINDOWS_RUNTIME = 'D:\CellMatchR-runtime'
```

Replace the example path with the one you used at setup. If you installed in
CPU-only mode, repeat `.\setup-windows.cmd -Device CPU` on upgrades.

### macOS setup

1. In **Terminal**, type `conda --version`. A version number means Conda is
   available. Existing Miniforge, Miniconda, or Anaconda installations can be
   used if this command works. If it says `command not found`, check whether
   you already installed Conda but have not initialized it for Terminal; see
   your Conda installer's shell setup instructions before installing a second
   copy.
2. If Conda is absent, install [Miniforge's macOS package](https://github.com/conda-forge/miniforge#macos-pkg-installers).
   In **Apple menu → About This Mac**, check whether the chip is Apple Silicon
   or Intel and choose the corresponding `.pkg`. During installation, select
   shell initialization. Close Terminal, open it again, and check
   `conda --version` once more. Continue only when it prints a version.
3. Enter the app folder if needed, then type `ls environment.yml` to
   confirm you are beside the file. Run setup:

   ```bash
   bash scripts/setup_unix.sh
   ```

   This creates an environment named `cellmatchr`. To refresh an existing
   environment after a code update, use the command under
   [Update an existing Git installation](#update-an-existing-git-installation).
4. Open `CellMatchR-app` on your Desktop (or at the location you chose) in
   Finder. Use `CellMatchR (macOS 27+).app` on macOS 27 and later, or
   `CellMatchR (macOS 26 and earlier).app` on macOS 26 and earlier. If macOS
   asks for Desktop access, click **Allow** when your app or project is
   stored there. Keep the `.app` inside the app folder because it runs
   the code stored there.

On an Intel Mac, choose Micro-SAM or Cellpose-SAM for segmentation.
micro-SAM2's separate macOS environment requires a PyTorch wheel that is
published for Apple Silicon. [PyTorch release files](https://pypi.org/project/torch/2.10.0/#files)

### Linux setup

1. In Terminal, type `conda --version`. If it prints a version, continue. If
   Conda is absent, follow the [Miniforge Linux installation instructions](https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl),
   choose shell initialization, reopen Terminal, then check
   `conda --version` again.
2. In Bash, enter the app folder and confirm `ls environment.yml` finds the
   file. Run setup. By default, it creates the environment alongside the
   app folder.

   ```bash
   bash scripts/setup_unix.sh
   ```

3. Open **CellMatchR (Linux)** from the applications menu, or run
   `bash run-linux.sh` from the app folder to see a terminal log.

To use a custom Conda prefix, set `CELLMATCHR_LINUX_ENV` on Linux or
`CELLMATCHR_MACOS_ENV` on macOS before running setup. Setup saves the selected
prefix for the desktop launcher. You can keep the app folder wherever you prefer.

### First-install model setup

Allow **around 20 minutes for first-time setup**. The time depends on your
connection and computer. Setup attempts the four defaults used by the Model Selection Wizard.
These are Micro-SAM `vit_b_lm`, micro-SAM2 `hvit_b_cells`, Cellpose-SAM
`cpsam`, and StarDist `2D_versatile_fluo`. The micro-SAM2 step also builds
and checks its separate Python environment for segmentation and retraining.
This can take 10 minutes or longer. Leave
the terminal open until **Setup complete**. The current model and elapsed
time appear next to download progress and speed when available. Captured
terminal output shows periodic progress lines.

The `2/4 micro-SAM2` status gives a roughly 10-minute estimate for preparing
its first-time Python environment. **Package download** shows progress for
dependencies such as PyTorch. The model’s encoder and decoder download
after that. Package resolution and extraction show activity and elapsed
time when the package manager has no download total.

On Windows, **Compute device detected** completes the GPU check. The next
message identifies the optional model stage. On macOS and Linux, the core
package check is followed by the model and runtime preparation status.

During the optional model stage, press **Ctrl+K** to skip the current
model or **Ctrl+C** to stop setup. Setup keeps going if a model fails and
prints its log path. Use
**Step 3 → Additional Pretrained Model Downloads** to retry. On an Intel
Mac, setup skips micro-SAM2 because its runtime requires Apple Silicon.
Upgrades of completed installs keep using the existing caches. On the first
launch of an older install without a completion marker, CellMatchR checks
basic dependencies in the background. Later launches use the saved marker.

As setup finishes, it hides the macOS app bundles and `run-linux.sh` in Windows Explorer.
Finder and Linux file managers that support `.hidden` hide the stock
launchers for other platforms. The files stay in place, so `git pull` can
still update them.

### Update an existing Git installation

Let analysis and training finish, then close CellMatchR. In the existing app
folder, run `git status --short --branch`. The standard release is on
`main`. Lines below the branch name list local changes or new files. Review
those files and save any work you need to keep before updating. If you
previously checked out a testing branch, run `git switch main` once your
work is saved. Then run `git pull --ff-only`.

After pulling, refresh the app environment to install the required Python
packages. Rerun `setup-windows.cmd` on Windows with your
[original runtime settings](#windows-setup). On macOS and Linux, run the
following from the app folder.

```bash
bash scripts/setup_unix.sh --update
```

The updater uses the saved environment path and accepts spaces in the app
folder. For an older custom install without a saved path, set
`CELLMATCHR_MACOS_ENV` or `CELLMATCHR_LINUX_ENV` first. To check dependencies
in a Linux environment, run:

```bash
linux_env="${CELLMATCHR_LINUX_ENV:-$PWD/../CellMatchR-linux-env}"
"$linux_env/bin/python" -c 'from importlib.metadata import version; print({p: version(p) for p in ("micro-sam", "torch-em", "zarr", "tifffile")})'
```

This version of CellMatchR expects Micro-SAM 1.7.0 and torch_em 0.8.1.
Tiled or compressed TIFF slides require Zarr 3. Compare the printed versions
with the pins in `environment.yml` if model checksums or TIFF reads fail.

If you moved the checkout, recreate the Windows shortcut with
`.\setup-windows.cmd -ShortcutOnly` from PowerShell, or rerun
`bash scripts/install_linux_launcher.sh` on Linux.

### Windows desktop updates

For a Windows installation cloned via HTTPS from the official repository,
open PowerShell in your published `main` folder after setup. Run
`.\setup-windows.cmd -DesktopShortcut` to create or replace **CellMatchR**
on your desktop. This only installs a launcher. It keeps your models,
projects and Python environment in place.

On launch, the shortcut checks GitHub for `main` and automatically applies
code updates when your checkout is clean and can move straight forward.
It uses that same folder every time. It refuses to open a folder switched
to `test`. The update check skips active CellMatchR sessions and local edits.
If GitHub is unavailable, the installed version opens after a short wait.
When Windows dependency files change, use the
[full upgrade instructions](#update-an-existing-git-installation).

To start without an update check, use **Launch CellMatchR (Windows)** or
`run-windows.cmd` inside the app folder. If you move the folder, rerun the
desktop command in its new location. You can remove the desktop shortcut at
any time.

### Update a ZIP installation

Download the latest ZIP and extract it into a fresh folder beside your old
app folder. Keep the old folder until you have moved any project data it
contains. From the new app folder, follow the environment update commands
above for your operating system. On Linux, run
`bash scripts/install_linux_launcher.sh` from the new app folder to update
the applications menu entry. Open the launcher in the new folder on macOS
or Windows.

## Choose the right input

Choose the acquisition type in **Step 2 → Input & Paths**. The two modes can
both encounter a `.lif` file; the file extension alone does not identify the
acquisition. CellMatchR checks its contents and skips a LIF in the wrong mode.

| Data | Mode | What happens |
|---|---|---|
| Zeiss `.czi` | **Confocal** | Read directly, one acquisition per sample. |
| Leica confocal `.lif` | **Confocal** | Read directly; stitched slide-scanner LIFs are skipped here. |
| `.tif` / `.tiff` microscopy images | **Confocal** | Read directly. |
| Nikon `.nd2`, Olympus `.oib` / `.oif` | **Confocal** | Available as beta readers; check a test image first. |
| Olympus slide-scanner `.vsi` | **Slide scanner** | Draw and export named, full-resolution regions. Keep its companion folder beside the VSI. |
| Stitched Leica slide-scanner `.lif` | **Slide scanner** | Draw and export regions; confocal LIFs are skipped here. |
| Tiled Zeiss `.czi` | **Slide scanner** | Draw and export regions on the mosaic. Each scanned area opens as a scene. |
| Hamamatsu `.ndpi` | **Slide scanner** | Draw and export regions on the whole-slide scan. |
| Large TIFF or BigTIFF slide | **Slide scanner** | Draw and export regions, including from an already converted scan. |
| Olympus `.oir` | Neither | Convert to TIFF in Fiji/ImageJ or another reader before using CellMatchR. |

For a VSI named `sample.vsi`, preserve the matching `_sample_` companion folder
next to it. Missing companion data can prevent the converter from opening the
scan. Keep the original acquisition files until you have checked exported
crops and masks.

TIFF previews use a stored image pyramid when available. For TIFFs with
explicit time and Z axes, the preview uses the first time point and a maximum
intensity projection through Z. Some tiled, compressed TIFFs need Zarr 3 in
the CellMatchR environment. The **Confocal** input browser can scan files
directly in the chosen root or one level of subfolders; **Skip subfolders** in
Step 3 limits the run to files directly in the root.

For slide scans, select **Laser fluorescence** when cells are bright labeled
signals, or **Brightfield stain** for dark stained cells such as Nissl. The
brightfield option adapts model input and the Parameter Wizard internally;
the image you see stays at its original stain brightness. Brightfield is
treated as one combined cell signal, **channel 0**. Color crops are exported
as RGB TIFFs, retaining the original colors for previews and compatible models.

## Step 1: Create or open a project

1. Choose **New Project**, enter a name, and select a folder path.
2. Click **Create Project Folder**. By default, CellMatchR creates a folder
   with the project name under that path. Uncheck **Create a new folder with
   the project name** to use the selected path directly. The project file
   and all output subfolders live there.
3. For an existing project, choose **Open Existing Project** and select its
   `cellmatchr_project.json` file. Click **Load Project Settings** to enable
   **Next**. Confirm the restored input and selected run before processing.

The project file stores paths and settings; masks, tables, and crops live in
the project output folder. You can open an earlier project with the current
app. CellMatchR restores the saved input type and slide signal. If a project
has moved, it reconnects project-local crops and ROI masks using the folder
that contains the selected project file. External raw image paths may still
need to be selected again in Step 2.

## Step 2: Select images and regions

### Confocal or direct-read images

Select **Confocal**, browse to the input root, and click **Confirm Input
Folder**. A common layout is one acquisition per subfolder:

```text
input-root/
  sample-01/sample-01.czi
  sample-02/sample-02.czi
```

Inspect the file list before proceeding. If a `.lif` is marked as a
slide-scanner acquisition, choose **Slide scanner** for that file instead.
You can also use TIFF files as direct input.

### Slide-scanner images

1. Select **Slide scanner**, then **Laser fluorescence** or **Brightfield
   stain**.
2. Click **Launch Slide Scanner Converter** and choose the VSI, stitched LIF,
   tiled CZI, NDPI, or TIFF slide. For CZI stacks, fluorescence uses a
   maximum-intensity projection across Z and brightfield uses the first focal
   plane. Both use the first time point.
3. Draw and name the regions you need. Save and export them as full-resolution
   TIFF crops and matching region masks.
4. After closing the ROI editor, review the saved ROIs in the converter
   window. Choose **Select another image** to process another slide, or
   **Done — return to CellMatchR** to continue to Step 3. The exported TIFF
   folder is selected automatically.

For a brightfield NDPI, select **Brightfield stain** to keep the original
colour in the preview and exports. You can draw separate ROIs around multiple
tissue sections on the same slide.

You draw on a reduced overview. For each hand-drawn ROI, CellMatchR maps the
polygon vertices into the full-resolution crop and fills the region on that
pixel grid. The `*_mask_fullres.tif` in `DONOTDELETE-MASK_FOR_VSI/` has the
same width and height as its image in `exports/`. Keep the overview mask and
polygon files with it for previews and compatibility with older versions.
Drawing precision still depends on the detail visible in the overview.

The normal export location is `VSI_Converted_TIFF/` inside the project. If you
convert the same or another scan later, inspect the output choice: existing
exports can be replaced or kept in a numbered folder. Step 3 lets you choose
among multiple converted outputs. The optional output and input folder
overrides in Step 2 are for data already stored elsewhere.

## Work with plugins

Plugins add optional tools to the Slide Scanner converter in Step 2. For
example, Atlas Match aligns a brightfield brain section to an atlas and adds
the selected regions as named ROIs. Once exported, they follow the same
segmentation and analysis workflow as regions you draw yourself.

### Install and enable a plugin

1. Get the plugin's `.whl` file from its author or release page. Keep the
   wheel intact and check the author's requirements for the CellMatchR
   version, supported systems, and any separate data or models. A plugin can
   run Python code with your user permissions, so install releases from
   authors you trust.
2. Open **Plugin Manager…** near the bottom of CellMatchR's left sidebar.
3. Click **Install…**, choose the wheel, and accept the trust prompt. The
   new row shows the plugin name, version, and **Disabled** status.
4. Select the row and click **Enable** when you want to use it.

The list belongs to your operating-system user account, so the plugin is
available across projects on that computer. If you use CellMatchR on another
computer, install the wheel there too. The manager checks the wheel against
your current CellMatchR Python environment. The plugin author supplies any
instructions for a separate prediction environment or external assets.

### Open a plugin in the Slide Scanner

1. Go to **Step 2**, select **Slide scanner** and the appropriate signal type,
   then click **Launch Slide Scanner Converter** and open your slide.
2. In the viewer's **ROI Editor** panel, select the enabled plugin and click
   **Open tool**. Use the controls in the panel that opens.
3. If the plugin adds named ROIs, review their placement in the viewer before
   exporting. Use the converter's regular save and export controls, then
   continue to Step 3 with the exported TIFFs.

You can use Plugin Manager during a run. A tool that's already open can
finish its work with the version it started with. To refresh the available
tools or pick up a change, finish or close the converter, choose **Done —
return to CellMatchR** in the slide picker, and launch the converter again
from Step 2. Selecting another slide in the same converter session keeps
that session's plugin list.

### Example workflow with Atlas Match

1. Open your slide with **Brightfield stain** and select **Atlas Match** in
   **ROI Editor**. In the Atlas Match panel, browse to the labelled atlas
   library folder that contains `levels.csv`. The author supplies that
   library separately from the wheel.
2. Check the displayed full-resolution pixel size. If the scanner metadata
   is unavailable, enter the verified value in µm/px. Click **Match section**.
3. Compare the atlas outline and region boundaries with the section. Inspect
   nearby candidate levels and adjust the fit if needed. Use the region labels
   and anatomical landmarks to verify placement before accepting a region.
4. Tick your regions and click **Add ticked regions as ROIs**. If you refit and
   want to replace an earlier ROI, delete that ROI in **ROI Editor** before
   adding the newly aligned region.
5. Save and export the regions as usual. The converter writes the TIFF crops
   to `exports/`, the masks to `DONOTDELETE-MASK_FOR_VSI/`, and a
   `*_plugin_rois.json` record in `intermediate_files/`. The record links each
   plugin ROI to its crop, coordinates, selected atlas level, and fit metadata.

### Update, disable, restore, or uninstall

| Action | How it works |
|---|---|
| **Update…** | Select a plugin and choose a newer wheel for that same plugin. Your Enabled or Disabled setting carries over. |
| **Restore Previous** | Switch back to the version saved by the most recent successful update. This option is available when a previous version is retained. |
| **Disable** | Hide the plugin from future converter sessions while keeping it installed. Select **Enable** to use it again. |
| **Uninstall…** | Remove the plugin from your account's registry. Saved crops, masks, and project outputs stay in the project, and separately stored atlas data and environments stay in their own folders. |

After any change, exit and relaunch an open Slide Scanner converter to apply it.

### Troubleshoot plugins

| Symptom | Check and next action |
|---|---|
| **Plugin Manager…** is missing | [Update CellMatchR](#update-an-existing-git-installation) and launch the updated copy. |
| The plugin is installed but absent from **ROI Editor** | Confirm the row says **Enabled** and relaunch the Slide Scanner converter from Step 2. Check that you opened the Slide Scanner viewer for a slide. |
| The wheel is rejected or a dependency is missing | Read the message in Plugin Manager. Check the author's supported versions, then use the matching wheel or update the CellMatchR environment. |
| A plugin update causes a problem | Choose **Restore Previous** if available, then relaunch the converter. |
| Atlas Match asks for a library or calibration | Select the folder containing `levels.csv` and check the slide's physical pixel size. |
| **Open tool** reports that the package is already importable | An older manual or editable installation may be present in the CellMatchR Python environment. Ask the plugin author for migration instructions before removing that copy. |

For plugin development, see the [CellMatchR plugin design guide](plugin-development.md).

## Step 3: Segment cells

### Select channels and a model

Click **Load Preview** to inspect channels; click the preview to toggle a
channel for prediction. You can also type zero-based IDs in **Channels to
predict**, separated by commas, such as `0,2`. For brightfield slide scans,
use `0` because the RGB stain is combined into one cell signal.

| Backend | Models shown in the app | Use it when |
|---|---|---|
| **Micro-SAM** | Built-in model types such as `vit_b_lm`, plus saved models | You want SAM-based masks or have a compatible fine-tuned checkpoint. |
| **micro-SAM2** | `hvit_t_cells`, `hvit_s_cells`, `hvit_b_cells` (default), `hvit_l_cells` | Try Base first for Nissl brightfield, or Tiny for a smaller model. |
| **Cellpose** | Cellpose-SAM (`cpsam`), Cellpose 2 (`cyto2`), Rat Nissl v2, plus saved models | You want Cellpose behavior or to compare its Nissl-specific option. |
| **StarDist 2D** | Built-in `2D_versatile_fluo`, plus saved models | Cells are reasonably star-convex. First use sets up StarDist and fetches its weights if needed. |

Select the **Segmentation backend** and then choose the **Model type** or
**Model for this run** shown for that backend. Saved
models in the shared library appear in the dropdown; an external checkpoint
can be browsed separately. Cellpose 2 and Rat Nissl v2 use a separate legacy
runtime, which is prepared on first use. Rat Nissl v2 came from juvenile rat
cresyl-violet images; test it on your own tissue before relying on it.
Changing backend or model does not delete other segmentation runs.

Before loading a model, Step 3 checks the channel metadata of each image or
Leica scene. It uses your project’s saved channel layout when available.
Otherwise it uses the most common layout and asks you to choose if there
is a tie. An image missing any requested prediction channel is skipped
and counted separately from completed images. If metadata identifies a
different channel order or stain, confirm the displayed channel mapping
before the image is segmented.

Images with a different total channel count can still be segmented when
all requested channels are present. The yellow warning and segmentation
log list the channel differences, skipped images, and images awaiting a
decision. Select which of those completed images to include before using
Review or Analysis. Excluding an image keeps its masks on disk. Use
separate projects for images acquired with different settings. Analyze
each project separately and combine the exported summaries if appropriate.

### Compare models on a patch

Open **Model Selection Wizard** in Step 3. Choose the channel you plan to
segment and click the first image to place a square. The second panel
previews the selected patch at a larger scale. Use **1,024 pixels** to include
more cells, or select **768** or **512** for a smaller area. Pick a patch
that includes dim cells or uneven background as well as obvious cells.

Click **Compare models** to test Micro-SAM, micro-SAM2, Cellpose-SAM and
StarDist on the same patch of the selected channel. Add or remove models as
needed. Keep one model to compare just its preprocessing methods. The wizard
tests each compatible method and displays all results in a grid. Scroll down
for more models and sideways for more preprocessing methods. Model names
stay on the left and method headings stay at the top. **Raw input** uses
original pixel values with the model's own normalization and is available
for micro-SAM2 and Cellpose-SAM. **Suggested** highlights mark methods chosen
from experience. Results can vary by image. If a preview fails, open **View log**.

Compare the predicted outlines with the source patch at the left. Hold
**H** or **Hold to hide ROIs** to see the images without outlines, then
release to show them again. **2× center** zooms all previews together.
Use **Full patch** to reset the zoom or **Full screen** for more room.
Click a result to highlight it, then click **Confirm selection** to apply
its model and preprocessing and return to Step 3. Each comparison uses
one channel at a time.

To use different models on different fluorescence channels, first select
two or more channels in Step 3 and enable **Use different models and
preprocessing per channel**. Open the Model Selection Wizard, select a
channel, compare its previews, and apply the one you want. Reopen the wizard
for the next channel. The assignments appear below the wizard button.
Channels without an assignment use the shared settings above. The Parameter
Wizard uses the assignment for each channel when it prepares filter previews.
During a full run, CellMatchR keeps each model loaded while it processes
every image for the channels assigned to that model. Each channel still
uses its own preprocessing.

Use **Parameter Wizard** in Step 3 to set filters from a larger area around
the comparison patch. When the input and model settings match, it doubles
the width and height where the image allows (up to four times the area).
It runs the selected model on that crop for each configured channel. If the
comparison patch already covers the image, it reuses that channel's saved
prediction. Without a matching preview, it uses the first image as usual.

Starting a full segmentation run after choosing a model saves the source
patch, prediction images, masks and model settings under the project's
`Model_Wizard_Previews/<segmentation run>` folder. When you reopen the
project, **Model Selection Wizard** opens the saved comparison. Choose
**Change channel, patch, or models** to run a new comparison. The **Parameter
Wizard** can use the saved patch location after a restart.

### Additional Pretrained Model Downloads

Open **Additional Pretrained Model Downloads** beside **Segmentation backend**
in Step 3 to prepare a model ahead of time. The Model Selection Wizard
and segmentation can also download the
weights they need on first use.

1. Choose a model in the dropdown. It lists models that still need weights
   and their approximate download sizes. The **Downloaded models** list shows
   models whose weights are already cached on this computer.
2. Click **Download selected model**. The status and log show what the app is
   doing. First use can also install the backend runtime. A micro-SAM2
   microscopy model downloads its encoder and decoder separately, so the
   status identifies the current file. Slow transfers can switch to parallel
   connections and keep the bytes already received.
3. Once complete, the model moves into **Downloaded models**. The Model
   Selection Wizard and Step 3 share the same model cache across projects.
   Choose the model in Step 3, or add it to a wizard comparison.

Micro-SAM checks for cached weights first, then tries its official source.
If that source fails for `vit_b_lm`, CellMatchR tries a pinned Hugging Face
mirror and verifies that the files match the official encoder and decoder.
You can also use **Import Micro-SAM weights** to add verified files from
another computer.

### Run micro-SAM2

For Nissl, choose **Slide scanner → Brightfield stain** in Step 2, then
choose **micro-SAM2 → hvit_b_cells** in Step 3. Use channel **0**. The model
receives the original RGB pixels and applies its own normalization.
Grayscale brightfield TIFFs use their original single channel. For
fluorescence, each selected channel is segmented separately using its
original intensity values. The **Preprocessing mode** box shows the input
used by micro-SAM2. The **Parameter Wizard** uses the same model input and
measures brightness in the saved channel.

Fresh setup prepares the separate Python environment and the default
`hvit_b_cells` weights. Segmentation and the wizards fetch any missing
weights and prepare the runtime if needed. The runtime and built-in model cache live
in `~/CellMatchR/MicroSAM2` and are reused across projects. Select saved Micro-SAM2 **.pt** weights
under **Micro-SAM2** and Micro-SAM **.pth** weights under **Micro-SAM**.
Both can use corrected masks from any family in Step 6.

Use a new output run when comparing the two versions. On a small comparison of
published 20× Nissl fields, micro-SAM2 Base found more annotated objects with
original RGB than either model using inverted grayscale. Results can vary
with stain, tissue and scanner. Use **Test run** to inspect a representative
image before running the batch.

### Adjust sensitivity and filtering

Start with a **Test run** on the first file. For Cellpose, the main controls
are:

| Control | Starting value | If real cells are missed | If background is detected |
|---|---:|---|---|
| Cell diameter | `0` (automatic) | Set an appropriate typical diameter if scale looks wrong. | Check whether the size matches the cells. |
| Cell-probability threshold | `0.0` | Lower it to allow dimmer cells; expect more false positives. | Raise it for stricter detections. |
| Flow threshold | `0.4` | Raise it to retain more irregular masks. | Lower it to reject more poorly shaped masks. |

**Object Filtering** applies after prediction. A filter value of `0` disables
that filter. Available bounds cover minimum and maximum object area in pixels,
maximum major/minor axis ratio, and raw signal. Fluorescence uses a **minimum
mean raw intensity**; brightfield uses a **maximum mean raw brightness** so
darker stained cells can be kept. Per-channel filter overrides are available
for fluorescence. Be careful with strict filters: an object removed here will
not appear for later validation or analysis.

The **Parameter Wizard** segments the calibration area without object filters,
then lets you pick example cells to derive size, shape, and signal thresholds.
For multi-channel fluorescence, click **Save & Next Channel** to calibrate
each selected channel. If the first image lacks a selected channel, the
wizard looks for it in later images and names the sample it uses. It lists
channels it could not find and keeps their existing thresholds.
For brightfield it shows the original stain brightness.

**Allow 15% leeway (recommended)** starts checked for both slide scanner
and confocal images. The wizard shows the picked value and the resulting
limit. If precision is your top priority, uncheck it to use the exact values
for that channel. You can switch back and forth without picking again.
The wizard always recalculates from the original picks.

| Pick | With 15% leeway | What this allows |
|---|---|---|
| Smallest valid cell | 100 pixels → minimum 85 | Smaller cells |
| Biggest valid cell | 600 pixels → maximum 690 | Larger cells |
| Least round cell | Axis ratio 2 → maximum 2.3 | More elongated cells |
| Faintest fluorescent cell | Mean intensity 100 → minimum 85 | Dimmer cells |
| Faintest dark-stained cell | Mean brightness 100 → maximum 115 | Lighter staining |

Use **Off (0)** to remove a pick. Once you pick a cell or choose **Off (0)**,
any remaining blank criteria for that channel also save as zero. To keep the
existing settings, leave the channel untouched or click **Reset picks**.
Use a representative image and check the results before processing a full batch.

**Preprocessing mode** changes model input. For brightfield, inversion is
handled in the backend as needed; the visible image is not inverted. **Tiling**
controls tile height, width, overlap halo, and QC overlay downsampling. Smaller
tiles may help memory-limited machines but can change boundary behavior; test
an image before a large run.

### Run and compare

**Dynamic Segmentation Acceleration** is off by default. Turn it on before
starting or resuming segmentation to let CellMatchR run tiles in parallel.
This uses more computing power and can heat up your computer significantly.

**Detected resources** shows the CPU and GPU model names, logical CPU count,
and available system RAM before you start. CUDA displays free and total VRAM.
Apple Metal displays its recommended memory budget because it shares system RAM.
Use **Refresh readings** to get a current snapshot.

Set the maximum **system CPU (%)**, **system RAM (GiB)**, and **GPU memory
(GiB)**. Blank memory fields use automatic budgets. The run starts with one
worker and gradually adds more after sustained headroom, up to the number of
logical CPU cores. It reduces the number of workers when resource pressure
rises or extra workers slow tile prediction. The limits govern worker
admission. A tile already running can briefly exceed a target, and the one
worker needed to run segmentation stays available.

With CUDA, the GPU cap uses the active device's VRAM usage. On Apple
Silicon, Metal's working-set recommendation and available system RAM both
constrain scaling because the GPU shares memory with the CPU. CPU-only
systems use the CPU and RAM limits, including CPU-based StarDist. StarDist
on GPU and other runtimes with unavailable GPU telemetry stay at one worker.
Tile stitching order and segmentation
resume records stay the same.

Click **Run Segmentation**. **Test run** processes only the first file and
saves per-tile debug PNGs. After an interruption, select the run at the top
of Step 3 and click **Continue this run**. CellMatchR records each image channel after its prediction
and enabled quality-control exports are saved. Each model pass records its
own progress. Resume checks completed predictions and reruns the unfinished
channels. For older runs it verifies saved TIFFs against their split-image
dimensions before reusing them. If a reviewed TIFF cannot be verified,
restore a valid copy or start a new segmentation run to preserve the review.

New Micro-SAM 1 runs use each channel's minimum object size both when
generating and filtering masks. Resuming a run started before this change
keeps its original generation threshold so all masks in the run use the same
method. Start a new run to apply the corrected threshold to all images.

Step 3 locks the selected run's backend, model or checkpoint, preprocessing,
per-channel model assignments, filters, and tile geometry. Click
**Settings locked** to start the next numbered run and optionally add a name.
Keep the previous run if you may want to resume, review, or analyze it.
You can remove an unfinished run from the picker after confirming twice.
It moves to the system Trash or to **Archived Segmentation Runs** inside the
project. Separate Analysis folders stay in place. To restore an archived run,
move its folder back to the project root and reopen Step 3.

Older runs may have saved their models and channels without recording
filtering or tiling. CellMatchR locks the model settings it can verify and asks
you to confirm the missing settings before resuming. Direct CLI users can
confirm with `--confirm-legacy-settings`. In Steps 4 and 5, select the run
you want to review or analyze.

## Step 4: Correct and validate predictions

Step 4 is optional for basic analysis. Choose the **Channel to Validate** at
the top. **Load Preview** shows that channel in the first input image. Use
the arrows to browse other channels for reference. If you have multiple
segmentation runs, choose the one you want to review in the same panel. The
preview uses the same controls as Step 3. You can do Bulk Review, Individual
Object Review, or both. Analysis uses saved corrections and review decisions
from the run you analyze.

### Bulk Review

Click **Review Segmented Images** to open whole images in Napari. This is a
quick way to paint in missed cells and remove obvious false detections. Small
errors can remain after a whole-image pass.

For brightfield slides, the editor shows the original stain colors from the
matching TIFF. The prediction masks and drawn ROI stay aligned with that
image. If the color TIFF is unavailable or the source is grayscale, the
editor uses the saved grayscale channel. Images up to 4,096 pixels on the
longest side display at full resolution. Larger images use a 2× downsampled
overview. Brush edits are always saved on the original image's pixel grid.

| Task | Action |
|---|---|
| Adjust the display | Select **Raw Image** or **Original brightfield (RGB)** in the layer list on the left. Adjust **contrast limits** and **gamma** to see the cells clearly. Check both settings on each image to keep your review consistent. Bulk Review resets contrast limits when you change images. These adjustments affect only the display. |
| Add a missed cell | Click **Add missed cells** and paint it. Each disconnected painted area becomes a separate object. For touching cells, use different label colors. |
| Fill a closed outline | **Autofill enclosed shapes** is on by default. Close the loop and release to fill it. Open strokes stay open. Both the outline and the fill preserve occupied pixels. |
| Remove or replace a saved cell | Click **Remove saved objects** and touch the ROI. The entire manual or predicted object immediately disappears. Switch back to **Add missed cells** to redraw in the freed space before saving. |
| Switch tools | With the image in focus, press **T** to switch between the green Add and red Remove tools. Switching back restores your brush colour. |
| Switch brush colour | With the image in focus, press **Tab** to cycle yellow → cyan → magenta → yellow. This selects the Add brush. Use different colours for touching cells to keep them separate. |
| Check coverage | Enable **Show dotted grid**. Set **X · Columns** and **Y · Rows** independently from 2 to 100. Both start at 5. For a wide image, try 8 columns and 3 rows. The grid follows the image as you pan or zoom and never appears in saved masks. |
| Hide or show predicted ROIs | Press **H** to toggle the **Existing ROIs** layer. Your current brush marks stay visible. |
| Undo an addition or removal | With the image in focus, press **Cmd+Z** on Mac or **Ctrl+Z** before saving. This reverses the last edit even after switching tools. If one stroke removed several objects, one undo restores them together. |
| Redo an edit | Press **Cmd+Shift+Z** on Mac or **Ctrl+Shift+Z** on Windows and Linux. A new edit clears redo. Saving or changing images clears the edit history. |
| Paint or navigate | Right-drag, or hold **Shift** and left-drag, to pan. Your next plain left-drag uses the same tool. Press **P** for paint mode and use `[` and `]` to change brush size. |
| Save changes | Click **Save & Next** to move forward, **Skip** to leave the current image untouched, or **Previous** to go back. **Finish** becomes available on the last image. |

On a Mac using an iPad as a Sidecar display, Apple Pencil draws or erases, one
finger pans, two fingers pinch to zoom, and Pencil double-tap switches tools.
This behavior is enabled
only for Sidecar; normal Napari mouse controls remain available. **Test mode**
in Step 4 processes one image and saves to a `DEBUG_` file so you can inspect
the result before changing production masks. Napari's ordinary eraser on the
**Add ROIs here** layer reshapes an unsaved addition; use the red removal
button for a saved ROI. On the first normal save, the
editor keeps an untouched copy of the prediction beside the active mask.
The active mask is updated so existing analysis and older app versions still
read the corrected cells. Added objects are listed in
`_manual_additions_chN.tsv`; removed model predictions are listed with reason
`ARTIFACT` in `_manual_deletions_chN.tsv`. Removing a manually added ROI does
not count as an erased model prediction during retraining. A project edited before this feature
cannot recover an original prediction that was already overwritten; its next
edit preserves the mask as it exists then. Editing a mask after validation
may flag only affected objects for revalidation; check the validation status
before analysis or retraining.

To repair older additions, go to **Step 4 → Review Segmentation** in the main launcher.
In the **Bulk Review** section, expand **Advanced settings** and click **Review added ROIs…**.
The repair window includes only images with saved original additions in the selected run and channel.
If none are found, a message asks you to complete Bulk Review and save your added objects first.
The repair window shows one whole image. All identifiable original manual
additions have hollow blue outlines. A black-and-white line follows the shared edge
where two original additions with different ROI IDs touch. Zoom in to see the
edge at the original image resolution. The right sidebar gives the color key and
whole-image counts. Green marks surviving objects from the saved model prediction,
orange marks previously saved redraws, and gray marks other saved objects whose
origin cannot be verified. A gray line marks the slide region when present.
Filled saved objects are protected. Click **Draw new objects**
to paint over the guides with the yellow, cyan, or magenta native-resolution brush. Separate
strokes that do not touch become separate cells. Use different brush colours
for touching cells. **Erase new strokes** and undo work on the new drawings.

Press **Enter** or **Save image** when the image is ready. **Archive originals**
removes that image’s original additions from the active mask. A ZIP in the
image folder’s `.roi_repair_archive` contains the original TIFF and a JSON
list of the original IDs for manual recovery. **Keep originals active** keeps
those labels alongside nonoverlapping new objects. Cancel returns to drawing.

**Review new objects individually** opens the newly drawn objects with fresh
IDs. Saved decisions are resumable. Older cells keep their own validation status.
The normal Individual Object Review route also uses the repair queue for a
repaired image.

### Individual Object Review

Complete **Bulk Review** and save your corrections first. Then click **Review
Individual Objects** to check each detection in the corrected masks and save a
decision. This takes longer and gives you finer control over which objects to
keep and how to label them. Open **Channel names and colors…** to customize the
display, including reference channels you did not segment. Use **Refresh** to
update the progress list after closing the review window.

For slide crops, **Review inside ROI only** starts checked in the image chooser.
It uses the same drawing as the cyan **Drawn slide region** outline in Bulk
Review. A cell qualifies if even one pixel of its mask lies inside the ROI or
on its boundary. You review the entire cell, including any part extending
outside. The surrounding image stays visible for context.

Uncheck the box to include cells completely outside the ROI in the saved crop.
Switching back and forth preserves decisions by cell ID. The same setting
applies to **Review completed labels**. If the drawn mask is missing or
ambiguous, restore the matching mask or uncheck the box to review the whole
crop. Ordinary images without a drawn slide region keep their usual workflow.

**ROI ✓** indicates that all cells in the drawn region have been reviewed.
For that crop, Step 5 accepts this status under **Fully reviewed images only**
with **Auto** or **Use ROI**. Step 6 can use the completed labels for training
within the drawn ROI. Outside cells retain their original review status.

Hold **Z** to hide the ROI outlines in every view. Release **Z** to restore
the previous visibility. In the Notes box, **Z** types normally.

Use **ARTIFACT** for incorrect predictions. Use **NO** for correctly segmented
cells that fall outside the classification criteria you defined. Click **Hide**
in the **Notice** above the decision buttons to collapse it for the current session.

If a prediction covers only part of a cell or extends too far, click **Edit
Mask…**. The small napari window opens the same close-up from the reviewer.
Use **Paint** or **Erase** to reshape the selected mask, then click **Save
Mask** to return to the same cell and continue reviewing it. The cell keeps
its ID and neighboring masks are protected. Click **Cancel** to discard
the edit, or use **Artifact** in the reviewer to reject the whole prediction.

The default keys are **Left = YES**, **Right = NO**, **Up = MAYBE**,
**Shift = ARTIFACT**, and **Down = Save & Next**. Click **Edit decision buttons…**
at any time to rename or add labels that match your study design. You can
customize up to six labels. **ARTIFACT** stays fixed. Enter the label, click
its key button, then press the shortcut. Shift, Down, and Z are reserved. If
an existing decision used Z, you can click the decision button or assign a new
shortcut. Your button names and shortcuts carry over to other images and
sessions on the same machine. Use notes and **Go Back** to revise an earlier
object. Decisions save as TSV files alongside the prediction files.

To share a set of buttons, open **Edit decision buttons…** and choose
**Save profile…**. Pick a folder and file name. The **`.cmrlabels`** file
contains the button names, shortcuts and default review label. Click **Apply**
to use any edits on this computer. On another computer, use **Load profile…**
and select the `.cmrlabels` file. Loading applies the profile immediately
and remembers it for the next image and session. It leaves previously saved
cell decisions unchanged. The fixed shortcuts stay the same for every profile.

To revisit saved decisions, select an image and click **Review completed labels
(e.g. Maybe)…**. To review a channel across the run, use **Review → Review
completed labels across images…**. Finish individual review for the channel
before reopening its labels. The dropdown starts on **MAYBE** or the name you
gave that button, and includes earlier labels saved in completed reviews.
The sample chooser shows the number of labeled objects by channel, with a
dash for unreviewed images. Use **Save & Next** to keep or change each label.

For training, **YES**, **NO**, and **MAYBE** are cell labels and are targets by
default. **ARTIFACT** marks an incorrect prediction. You can choose one or
several cell labels in Step 6 for a specialized model. If the goal is high
recall, add genuinely missed cells in the mask editor. A missing prediction
has no object to validate in the existing list.
For an older project where **NO** was used to mean an incorrect prediction,
review those decisions before retraining. Mark incorrect objects ARTIFACT, or
select only the cell labels you want as training targets. Existing analysis
and segmentation outputs are not changed by retraining.

## Step 5: Analyze results

### Images to analyze

Choose a **Segmentation run**. This selection is shared with Step 4. The
input card shows how many segmented images are available and how many have
completed individual object review on every predicted channel. **All images**
is the default. Choose **Fully reviewed images only** to exclude partial and
unreviewed images. Analysis applies saved mask corrections and excludes
objects marked **ARTIFACT** when using valid saved decisions.

Click **Load Preview** in **Channel Preview** above **Images to analyze**.
As in Segmentation, use **◀** and **▶** to check one channel at a time.
The preview uses the first eligible image with saved channels in the selected
run or imported projects. **✔ selected** marks channels with a saved mask.
The preview is read-only and loads in the background only when requested.
Each fluorescence channel has its own display contrast. Brightfield slides
appear as one **Channel 0** in the original colour, with the drawn ROI
outlined. If the matching colour crop is unavailable, as can happen with
imported projects, the preview uses the saved grayscale image. Brightfield
intensity measurements always use that same grayscale channel.

The fully reviewed count includes **ROI only** images when you select
**Auto** or **Use ROI**. With **Use whole image**, a yellow warning indicates
how many images still have unreviewed cells outside the ROI. **Fully reviewed
images only** skips those images. With **All images**, CellMatchR asks for
confirmation before including unreviewed cells in whole-image analysis.

**Region for all images** applies to the current run and imported images.
You can combine any region choice with either review filter.

| Choice | What gets measured |
|---|---|
| **Auto** (default) | Drawn slide crops use the full-resolution mask when available. Earlier exports use the saved polygon or a matching overview mask. The report flags missing slide regions. Other images use the whole image, with additional within-tissue statistics when a tissue mask is available. |
| **Use ROI** | Only pixels inside the region contribute to counts, area, intensity and IoU. An object crossing the outline contributes only its inside pixels. When both a drawn slide region and a tissue mask are present, CellMatchR uses their intersection. Images with missing, invalid or empty regions are flagged and omitted from measurements. |
| **Use whole image** | All objects in the saved image or rectangular slide crop are eligible. Tissue masks and drawn slide boundaries are ignored. This keeps the saved masks intact and cannot recover pixels outside an exported crop. |

The HTML report and project workbook record the selected mode. The per-image
workbook shows the region actually measured for each image.

**Import another CellMatchR project** lets you choose its project file and a
segmentation run. The app copies the masks, original split channels, and
review records into this project's `Analysis_Inputs` folder. The import is a
snapshot and updates the image counts when it finishes.

**Import external Fiji or TIFF masks** opens a separate window for choosing
original TIFF images, matching them by filename to object masks, and
correcting those matches manually. Use a Fiji `.roi` or ROI ZIP, a labeled
TIFF, or a binary TIFF. Binary foreground is split into connected objects.
The mask and image must use the same pixel coordinates.

The same window has a **Tissue ROIs for the current run** tab. In **Auto**, tissue masks
classify an existing object as inside the tissue region when its center lies
inside the outline or when any pixel touches it. They also preserve the
whole-image statistics. Use **Review filename matches** to resolve ambiguous
names. If the filename match is ambiguous or the dimensions differ, review
the overlay before using the alignment. You can use the whole image or
choose a replacement mask. Older review decisions without channel
assignments may also require confirmation before analysis.

### Selected outputs

**Every output includes an object count automatically.** Keep the defaults
to count objects on each predicted channel. After **Run Analysis**, open the
**Summary** sheet in `Analysis/combined_analysis_summary.xlsx`. For example,
`channel_1_roi_intensity_ch1_count` gives the number of Channel 1 objects
in each image. The project workbook totals these counts across images.
If you only have a mask, choose **Area** for a count and size per object
without needing an intensity image.

Click the circled **?** beside **What to extract** to open the **Analysis
output guide**. Select a measurement to see its units, calculation, example
and exported columns. You can keep the guide open while choosing outputs.
Press **Esc** in the guide to close it.

Choose an ROI source and the measurements. Intersections use pixels shared by
all selected predicted channels. Unions use pixels present in any selected
channel. For either combination, pixels touching along an edge or corner form
one region with a new ID. A union can merge adjacent cells. Single-channel
ROIs retain their original object IDs even if clipping separates parts of a cell.

The intensity channel can be any original split channel. For example,
**Channel 1 ROI** with **Channel 4** measures Channel 4 values inside
Channel 1 objects. **Add or update output** adds the selection to the
full-width table. Double-click a row to edit it. **Use defaults** restores
area and mean, minimum, and maximum intensity for each predicted channel
measured on its own image.

Choose **Cell labels** just above **Add or update output**.
Open **? → Cell labels** in the Analysis guide for a worked example.

- **All** includes unlabeled cells and cells with any saved classification.
  CellMatchR automatically excludes **ARTIFACT** from cell totals, measurements
  and IoU. It reports excluded artifacts separately.
- **YES** measures only objects labeled YES. **YES + MAYBE** pools objects
  with either label in one output. Custom labels appear here too.
- **All** is the only full-set option. For YES, NO and MAYBE, the menu also
  offers three single labels and three pairs. With four labels, it adds
  three-label groups too. For projects with more than six labels across
  different profiles, use **Choose a combination…** to select a group.
  Previously saved labels remain available after a button is renamed.
- The full count breakdown is automatic. For example, an image with 12 YES,
  5 NO, 3 MAYBE, 2 unlabeled cells and 1 ARTIFACT has **22 total cells**.
  **YES + MAYBE** measures 15 of those cells. Both selections report all
  label counts and the one excluded artifact.

For example, choose **Channel 1 ROI**, measure **Channel 4** and select
**YES + MAYBE**. CellMatchR uses the saved Channel 1 classifications and
samples Channel 4 pixels. For intersections and unions, the label selection
applies to each source mask before combination. The separate IoU report
uses all cells remaining after artifact removal.

Adding the same ROI source, label group and intensity channel again replaces that row.
To measure the same cells on two channels, add one output for each channel.
Geometry alone needs no intensity channel. Check **Selected outputs** before
running the analysis.

### Measurement reference

Each measurement describes **one object** after any clipping. For example,
if **Use ROI** retains 80 of a cell's 100 pixels, its area is 80 px² and its
intensity measurements use those retained pixels. Its centroid, perimeter
and shape can also change.

#### Signal inside the object

Step 5 uses the original split channel after any Z projection. Model
preprocessing and display contrast leave these readings unchanged. In
brightfield, darker stain gives a lower grayscale value. Compare images
with consistent exposure, gain and bit depth.

For a cell with four pixel values **2, 2, 4 and 12**, the mean is **5**, the
median is **3**, the mode is **2** and the integrated density is **20**.
The bright pixel raises the mean. The median better describes a typical
pixel in this example. Use integrated density when total signal matters
and remember that a larger cell can have a higher sum at the same mean.

| Option | What the value means | Object CSV columns |
|---|---|---|
| Mean gray value | Sum of finite pixel values divided by their count, in gray levels. Every pixel contributes equally. | `mean_intensity` |
| Min & max gray value | Darkest and brightest values in gray levels. One hot pixel can determine the maximum. | `min_intensity`, `max_intensity` |
| Standard deviation | Variation in gray levels within this object. The sample standard deviation uses a divisor of *n* − 1. A single finite pixel gives 0. | `intensity_std` |
| Median | Middle gray value after sorting. For an even number of pixels, the two middle values are averaged. | `median_intensity` |
| Modal gray value | Most frequent exact value, with no binning. Ties return the smallest value. If every value is unique, this returns the minimum. | `mode_intensity` |
| Integrated density | Sum of finite pixel values, in gray levels × pixels. Step 5 applies no additional background subtraction or area calibration. | `integrated_intensity` |
| Center of mass | Intensity-weighted position in pixels. For each axis, sum position × intensity and divide by total intensity. A zero total gives blank coordinates. | `center_of_mass_y`, `center_of_mass_x` |
| Skewness | Mean of z³. A few bright pixels can produce a positive value and a few dark pixels can produce a negative value. | `intensity_skewness` |
| Excess kurtosis | Mean of z⁴ minus 3. Extreme pixel values can raise this measure. A normal distribution has a reference value of 0. | `intensity_excess_kurtosis` |

Intensity calculations ignore NaN and infinite values. With no finite values,
these fields are blank. Skewness and excess kurtosis are dimensionless. For
these two measurements, z is the pixel value minus the object mean, divided
by the population standard deviation (divisor *n*). Both fields are blank
when all finite values are equal.

#### Size, position and shape

Coordinates start at **(Y, X) = (0, 0)** at the top left of the saved image
or slide crop. Y increases downward and X increases to the right. The
**Centroid** gives each pixel equal weight. For two pixels at (4, 6) and
(4, 7) the centroid is (4, 6.5). If their intensities are 1 and 3,
**Center of mass** shifts toward the brighter pixel to (4, 6.75).

**Slide scanner crops also include full-slice pixel positions** for the
selected coordinate measurements. These share the same zero-based axes as
the crop. Each scene has its own origin at the top left of the original
full-resolution image. The values are in pixels, independent of the
overview zoom or microscope stage position.

| Measurement | Within the crop | Within the full slice |
|---|---|---|
| Centroid | `centroid_x`, `centroid_y` | `slide_centroid_x`, `slide_centroid_y` |
| Center of mass | `center_of_mass_x`, `center_of_mass_y` | `slide_center_of_mass_x`, `slide_center_of_mass_y` |
| Bounding rectangle corner | `left_x`, `top_y` | `slide_left_x`, `slide_top_y` |

For example, if a crop starts at X = 1,590 and Y = 44,627, a local
centroid at X = 50.5 and Y = 100 maps to X = 1,640.5 and Y = 44,727.
Width and height stay the same. **Use whole image** measures the entire
saved crop and still applies this offset. Matched-object tables include
the same coordinates for each partner when requested.

The image summary records `slide_origin_x`, `slide_origin_y` and
`slide_coordinate_status`. Keep the converter's GeoJSON and overview
metadata with older projects. If the origin is missing or the recorded
crop dimensions disagree with the image, the full-slice positions stay
blank. The original crop positions remain available.

| Option | What the value means | Object CSV columns |
|---|---|---|
| Area | Number of included mask pixels, excluding holes. Multiply by pixel width and height to convert to physical area. At 0.5 µm per pixel in both directions, 200 px² covers 50 µm². | `area_px` |
| Centroid | Mean row and column of the mask pixels. The center can lie in a hole or outside a curved shape. | `centroid_y`, `centroid_x` |
| Perimeter | Boundary length in pixels, estimated along border pixel centers using a four-neighbor contour. A filled 3 × 3 square gives 8 px. A single pixel gives 0. | `perimeter_px` |
| Bounding rectangle | Smallest rectangle parallel to the image axes that contains the object. Top and left are pixel indices. Height and width include both endpoints. | `top_y`, `left_x`, `height_px`, `width_px` |
| Fit ellipse | Full axis lengths in pixels of an ellipse with the same spread of pixels around the centroid (normalized second central moments). Orientation runs from −90° to +90° relative to vertical. A nearly circular object has an unstable orientation. | `major_axis_px`, `minor_axis_px`, `orientation_deg` |
| Shape descriptors | Four dimensionless ratios that describe boundary irregularity, elongation and how completely the object fills its convex hull. See the formulas below. | `circularity`, `aspect_ratio`, `roundness`, `solidity` |
| Maximum Feret diameter | Longest straight span in pixels between points on the convex hull contour. A curved fiber can be much longer along its path. For a mask one row or column wide, CellMatchR uses the bounding rectangle's diagonal. | `feret_max_px` |

For **Shape descriptors**, let *A* be area, *P* perimeter, *L* the full major
axis length and *S* the full minor axis length. A zero denominator leaves
that ratio blank.

- **Circularity** is min(1, 4πA / P²). An irregular boundary tends to lower it.
- **Aspect ratio** is L / S. An ellipse with axes of 20 and 8 px gives 2.5.
- **Roundness** is 4A / (πL²). Elongation tends to lower it.
- **Solidity** is A divided by convex hull area. The hull spans holes and
  indentations. An 80 px² object inside a 100 px² hull has solidity 0.8.

### IoU object-matching report

This section appears when at least two channels have predictions. Choose
two predicted channels and a minimum IoU, then click **Add or update
IoU pair**. Add other pairs to include them in the same run. IoU is shared
pixels divided by union pixels. Within each pair of channels, objects match
once, in order of highest qualifying IoU. Each pair reports total and matched
ROI counts and the number of matched pairs. Select one or more original image
channels and measurements such as mean, minimum, maximum, or area. Intensity
is measured inside each matched object's own mask using the chosen channels.
When no pairs meet a threshold, the report and workbook show **No IoU found**.

For example, two masks covering 80 and 60 pixels share 40 pixels. The union
contains 80 + 60 − 40 = 100 pixels, so their IoU is 0.40. They qualify at
the default minimum of 0.35 and at exactly 0.40. A higher-scoring pair can
claim one of the objects first. Ties use ascending label IDs. Even at a
threshold of zero, a pair must share at least one pixel.

Choose **Channel 4** for a matched pair to measure that channel separately
over all 80 and all 60 pixels. Choose an **Intersection** output to measure
the 40 shared pixels alone. **Counts only** clears the optional measurements.
In `*_iou_ch1_ch2_matches.csv`, each row identifies both objects and their
areas, shared and union pixel counts, IoU and match rank. For example,
`ch1_matched_mean_intensity_ch4` is the mean Channel 4 value inside the
matched Channel 1 object.

### Reports and output locations

Click **Run Analysis**. When the report is ready, follow the green arrow
to **Open analysis report**. The report includes an overall summary first,
followed by a composite of all available source
channels in the first analyzed image and its statistics. The legend
identifies the outlines of analyzed ROIs and the overlap outlines of
accepted IoU pairs. When some
outputs need channels an image lacks, the report records those outputs as
unavailable and retains the outputs that can be calculated.

- The Analysis folder includes `project_analysis_summary.xlsx` for project
  totals and averages. The averages give each image equal weight.
- Both workbooks have a **Cell counts** sheet. The combined workbook lists
  each image by source channel and region. The project workbook and HTML
  report show totals by channel and region. These include YES, NO, MAYBE,
  custom labels, unlabeled cells and a separate tally of excluded artifacts.
  Different outputs can share the same cells. Use **Total cells** for the
  count before splitting by label. Avoid adding overlapping groups or regions.
  Expand **Cell counts for each image** in the HTML report to see the same
  breakdown. Each image’s `*_summary.csv` includes the total and label counts
  for every analyzed source channel, including zero counts.
- In `*_measurements.csv`, `cell_labels` identifies the requested group.
  The `decision` column beside `roi_id` gives the saved label or **Unlabeled**.
  For unions and intersections, it lists the channel, object ID and decision
  of each contributing cell, for example `Ch 1 #12 YES | Ch 2 #4 NO`.
  IoU match tables give each partner’s decision in a separate column,
  such as `ch1_decision` and `ch2_decision`. A group with no
  matching cells has count zero and blank averages in the image summary.
- `combined_analysis_summary.xlsx` has one row per image, with clickable
  links to the sample folder, object table, and IoU matches where available.
- **Individual-image analysis outputs are in the Segmentation folder** for
  each input. Look inside the sample's analysis subfolder. Imported samples
  have their own Segmentation folders inside `Analysis_Inputs`.
- `analysis_report.html` shows the full workbook and output paths as text.
  The Analysis log stays visible below the run controls. It and
  `analysis_errors.log` describe skipped images and errors.

In `*_measurements.csv`, filter by `measurement` before counting rows.
Each object appears once per selected output. Use `roi_source`, `roi_id`
and `intensity_channel` to identify it. A blank can mean that a column
belongs to another output. With valid review decisions, **ARTIFACT** removes
a prediction. **YES**, **NO** and **MAYBE** all remain in the count.

In the image workbook, `_count` gives the number of objects for one output.
`_in_roi_count` counts the subset with `inside_roi` true. When clipping is
the only boundary, these counts agree. Without any region the subset is
blank. A value such as `channel_1_roi_intensity_ch4_average_mean_intensity`
is the average of the Channel 4 means of Channel 1 objects. Each object
with a value contributes equally, regardless of size.

The project workbook repeats that averaging step across images. Image
means of 10 and 30 give a `mean_per_image` of 20 even if the first image
has many more cells. `images_with_value` shows how many images contributed.
Only counts have a `total_across_images`. A measured zero contributes to
the average. A blank does not. Check `analysis_status` and
`unavailable_outputs` for missing inputs.

If an older run truncated the source values, regenerate its splits by
starting a new segmentation run.

If results already exist for that run, CellMatchR asks **Replace analysis
results?**. **No** cancels and preserves them. **Yes** backs up that run's
previous generated results under `.analysis_backups/` in the project, then
runs the analysis. Other segmentation runs are not replaced. When reopening
a project after an interrupted replacement, the app checks unfinished backups
and attempts recovery.

## Step 6: Retrain a model

Use masks saved after correction in Step 4, or masks with completed individual
cell verification. Choose the segmentation run, one channel, the model family
to train, a starting model, and a **new model name**. If you leave cell labels
unselected, all cells left in a saved corrected mask become training targets;
erased predictions and cells explicitly marked ARTIFACT become background.
You do not need to verify every cell individually for this default mode. To
train selected labels, complete individual cell verification first. For
example, check **YES** and **MAYBE** to train on both, or check **YES** alone
to use only cells labeled YES. Masks from **any** model family are eligible.
For example, reviewed Micro-SAM masks can teach a Cellpose model.

**Initialize weights from** selects the starting model *within* the model
family being trained. It is not a save location and does not determine which
reviewed masks are used. Choose a built-in model or a saved fine-tuned model in
the dropdown. **Show advanced settings** contains an option to browse for an
external checkpoint. The named result is saved separately in the shared
library at `~/CellMatchR/Models`; it does not replace the built-in or earlier
model. You can select it for a later training round or in Step 3 for any
project. **Select the new model for this project's next segmentation runs**
also makes it the current choice after training.

![Step 6 starting model and new model name controls, circled in red](images/step7-model-setup.png)

*The red circles mark the starting weights and the name of the separate new model.*

### What each model and data control does

| Control | What to choose and what happens |
|---|---|
| **Masks to train from** | Select the current project's segmentation run whose masks you corrected in Step 4 or verified cell by cell. This supplies training targets; it does not choose the model whose weights will be changed. |
| **Channel to train** | Choose one channel found in that run. Step 6 trains one channel at a time; train channels 0, 1, and 2 separately if you need all three. The menu updates when the reviewed run changes. |
| **Cell labels to train** | Leave every box unchecked (the default) to use all cells in a saved corrected or fully verified mask. After completing individual review, check any saved label, including **MAYBE**, to train on those cells. Other cell labels become background in that training run. Erased predictions and ARTIFACT remain background. |
| **Model family to train** | Pick **Micro-SAM**, **Micro-SAM2**, **Cellpose**, or **StarDist**. This controls the training software, compatible starting weights, and later Step 3 model choice. Reviewed masks can come from a different family. |
| **Initialize weights from** | Choose a built-in model or a previously saved fine-tuned model **of the selected family**. Continuing a fine-tuned model creates a *new* model; the prior checkpoint stays available. Use **Other starting model** under advanced settings only for a compatible checkpoint that is not listed. |
| **Save new model as** | Give the result a recognizable name. The suggested name includes family, channel, and date; you can replace it. The field accepts 1–60 characters without slashes, backslashes, tabs, or line breaks. Each run creates a separate folder, even if you reuse a display name. |
| **Open Model Library** | Open `~/CellMatchR/Models` in Finder or your file manager. You do not need to choose a save path: this shared library is used by every project on this computer. |
| **Select new model for this project's next segmentation runs** | After successful training, make the result the current Step 3 choice in this project. The model also appears in the model dropdown for other projects. The original model and earlier segmentation outputs remain available. |

To compare models fairly, segment the same held-out image with each and
compare both with its human-reviewed mask.

### Build the training image library

The current project's selected run and channel are included automatically.
To include another project, click **Add another project**, browse to its
`cellmatchr_project.json`, and choose its reviewed segmentation run and
channel. Repeat for as many projects as you need. The project path is taken
from the selected file's folder, which also works for projects moved from
another computer. Other projects are read as sources; training results are
written to the **current** project. Click **Refresh image library** after
changing the sources.

The library checks training eligibility in the background. Each page loads
up to eight previews, with a spinning circle on each pending image. Use
**Previous page** and **Next page** to browse. Image selections and the
held-out image are retained across pages.

Previews combine the saved channels and show the slide ROI outline when
available. **Verified** images show green outlines for reviewed objects
other than **ARTIFACT**. A grey preview with a yellow **!** means individual
review is incomplete for that channel. A corrected mask can still train in the default mode
before individual cell review. Available training images list approximate
original proposals, ARTIFACT/erased predictions, and training target cells.
Completed cell-label counts (for example, YES, NO, and MAYBE) show all saved
cell labels, even when you select only some as training targets.
The listed counts help spot an unusual sample before starting; inspect the
mask in Step 4 when a count is surprising.

Changing the run, channel or project reloads the library automatically.
Click **Refresh image library** after saving corrections or decisions while
Step 6 is open. Uncorrected masks without completed cell
review are excluded from training, and the log lists why images were skipped.
With selected cell labels, corrected masks
without completed cell review and images containing none of those labels are
left out. Unchecking an image excludes it from this training run; it does not
delete the image or its validation. If some images are not ready for your
training choice, **Start Retraining** asks whether to use only the ready
images. Choose **No** to correct or review more images first; choosing
**Yes** does not change skipped images. When choosing a whole-image holdout, click the
**Choose held-out image from library** button and then that image's preview.
Keep at least one other included image for training.

![Step 6 image library and Add another project control, circled in red](images/step7-image-library.png)

*Use **Add another project** to bring in more reviewed data. Uncheck an image
to leave it out of this run. The Mac screenshot uses real VSI slide scanner
crops with illustrative review labels; the displayed counts are examples, not
measured model accuracy.*

The library also shows images that still need review, with the reason they
are unavailable for training. Converted slide-scanner images show the drawn
ROI outline in the library, channel previews, and **Review Segmented Images**.

### Choose a validation approach

You must choose one of these before **Start Retraining** becomes available:

| Choice | What stays out of training | When to use it |
|---|---|---|
| **Reserve one whole image** (recommended) | Click **Choose held-out image from library**, then click that image's preview. A green check on the preview confirms the selection. | At least two distinct corrected or fully verified image fields are available. This gives an independent before/after check. |
| **Reserve a small patch** | A randomly chosen patch around an ARTIFACT or erased prediction; its pixels and overlapping cell labels are excluded from training. | Only a small dataset is available, but it has a known incorrect prediction. Erased predictions can anchor the patch when the original prediction mask was saved by the editor. The default target is 8 incorrect predictions; the report records the random seed, exact patch location, and actual count. |
| **Use all images for training** | Nothing. The report evaluates an image used for training and clearly marks the result **in-sample**. | Very small datasets where an independent holdout would leave too little training data. Do not interpret this score as performance on new images. |

![Step 6 validation approach choices and held-out image button, circled in red](images/step7-validation-choice.png)

*The red circles mark the three choices and the button for picking a whole
image to hold out. Training stays unavailable until a choice is complete.
The screenshot shows a manually entered patch target of 3; the current
default is 8.*

Choose a holdout that resembles the images you intend to process later.
An independent holdout stays untouched by training; reserve more projects or
images for a stronger future comparison when possible.
Identical image pixels from saved runs are treated as one field for validation
splits. Holding out a whole image also keeps its copies out of training. Patch
validation excludes copies of the selected field and uses eligible crops
outside the patch.

The **Target incorrect predictions per patch (approx.)** field applies only
to the small-patch option. Its default is **8**, and it accepts **1–50**.
The app chooses a fresh random location around known incorrect predictions on
each run. Eight is an approximate target, not a required count: nearby
objects and image boundaries affect the actual patch. The report records the
random seed, patch coordinates, and actual incorrect-object count so you can
inspect exactly what was reserved. If the patch would leave no usable
training cells, choose a whole-image holdout or include more corrected data.

**Start Retraining** becomes available when the selected images and
validation choice are valid. Progress appears in **Retraining Log**. A
training run can take substantially longer than the short trial preset;
leave the app open until it reports completion or an error.

#### Did retraining help?

After training, find **Training result** below the log. **Before** uses the
starting weights you selected. **After** uses the newly trained model.
Both models predict the same validation images or patch with the same
preprocessing and tile settings, before Step 3 object filters. Where a drawn
ROI applies, the comparison scores only pixels inside it.

Each reviewed example shows **Validated cells** and **Artifacts** for the
displayed image or patch, within the ROI when applied. Validated cells are
individually labeled cells, including labels outside your training selection.
Artifacts count only objects marked **ARTIFACT**. An erased prediction does
not count as an artifact. **Reference cells** are the objects used for scoring,
which can include cells retained during bulk correction without individual
review. The same counts appear in `validation_metrics.csv` and `report.json`.

CellMatchR matches each prediction to at most one reference cell and vice
versa, starting with the strongest overlaps. A match requires an intersection
over union (IoU) of at least 0.50. IoU is the area shared by the two masks
divided by the area covered by either mask. Matching happens within each
image. The overall scores pool the resulting counts across images.

| Measure | How to interpret it |
| --- | --- |
| **F1 score** | Balances precision and recall. Calculated as twice the matches divided by the sum of detections and reference cells. Higher is better. |
| **Precision** | Matches divided by detections. Lower precision means a larger share of detections had no match. |
| **Recall** | Matches divided by reference cells. Higher recall means the model found more of the reference cells. |
| **Mean matched IoU** | Average mask overlap across matched pairs. Check recall alongside it, since missing difficult cells can raise this average. |
| **Detections and matched cells** | The model's total object count and the number that matched a reference cell. A correct total can hide offsetting misses and extras. |
| **Missed cells and false positives** | Reference cells without a match and predictions without a match. Lower is better for both. |

**Change** is After minus Before, calculated before rounding. An F1 increase
from 80% to 85% is **+5 percentage points (pp)**. Green indicates improvement
and yellow indicates a decline. Dashes and empty CSV fields mean the score
could not be calculated. For example, with no detections, precision is
undefined and recall is zero if the reference contains cells.

Check the reference, before and after overlays and the learning curve below
the table. If F1 rises while precision falls, inspect the extra detections.
Use a held-out whole image to assess performance on unseen data. A patch
chosen around a previous error tests a difficult area. Scoring a training
image only tells you how well the model fits that image.

The report flags bulk-corrected masks where remaining predictions count as
reference cells without individual verification. For a specialized model,
only the selected labels count as reference cells. Predictions on other real
cell types can count as false positives without changing their saved labels.

Choose **Open detailed retraining report** to view `report.html` in your
browser. The report compares models before applying the Step 3 size, shape
and intensity filters. It also shows how many of the manually added reference
cells each model found. This count uses the same one-to-one matches, label
selection and validation area as the overall scores.

**Reading the learning curve.** Loss measures the error the model is trained
to reduce. A falling training loss and rising validation loss can indicate
overfitting. Check whether the retrained model also finds more cells in a
reserved image and how many extra detections it introduces. Object F1 is
measured before and after training. Loss values from different model families
or training objectives are on different scales.

**Reading the epoch counts**

- **Requested** is the run length you chose, including any warm-up.
- **Completed** counts finished epochs in this run. Early stopping can make
  this lower than requested.
- **Selected** is the epoch that supplied the saved weights, counting from 1.
  Micro-SAM uses its best validation metric, Cellpose-SAM saves the last epoch,
  and Micro-SAM2 and standard StarDist checkpoints use the lowest validation loss.
  For example, a run could request 100 epochs, finish 19 and save epoch 8.
  The checkpoint criterion can differ from object F1. A blank or dash means
  the trainer or an older model record could not verify that value.

The horizontal axis uses the steps or epochs recorded by the training
backend. Validation can be less frequent than training. Empty entries in
`learning_history.csv` indicate that no value was recorded at that point.
Keep the HTML file with its accompanying plots and image previews when
copying the report to another computer.

Use **Open report folder** to find `validation_metrics.csv` under the project's
`Training_Reports` folder. It contains the overall table followed by every
image's results. The folder also includes the overlays, learning curve and
`report.json`, which stores rates as fractions from 0 to 1. If report
generation fails, the trained model stays in the shared library. Check the
log and report folder for details.

### Compare training runs

A corrected mask can teach a different model family. For example, you can
compare a Micro-SAM model and a Cellpose-SAM model on the same annotations.
The starting weights list shows **Downloaded**, **Not downloaded** or
**Incomplete** for the built-in choices. This is a quick local file check.
Opening the list does not download anything. Training fetches missing weights
on first use. StarDist can use its separate CellMatchR runtime and may need
extra setup time. Saved models appear alongside the built-in choices.

**Micro-SAM2** supports the Tiny, Small, Base and Large cell models
(`hvit_t_cells`, `hvit_s_cells`, `hvit_b_cells` and `hvit_l_cells`).
Start with Base. The download indicator checks for both the encoder and the
automatic decoder. On first retraining, older installations check the
isolated environment and install missing packages there. If setup fails,
retry after resolving the reported problem. Training never switches to the
main CellMatchR environment.

By default the automatic trainer updates the image encoder and the automatic
decoder. In **Advanced settings**, check **Keep image encoder frozen** to
train just the automatic decoder.
One epoch presents each eligible project tile once plus any repeats requested
by the preset. Validation uses the same reserved tiles every epoch. The
export includes the weights needed for another round or for prediction.
Compare object F1 on a held-out image before adopting the new model. A lower
validation loss can still give poorer object counts or outlines.

Use the same project tile size for training and prediction. For a trained
Micro-SAM2 model, Step 3 sends each project tile to the model intact.
Built-in models retain their original automatic subdivision of large tiles.
On large images, a comparison against a built-in model can therefore reflect
both the new weights and the change in the field seen by the model.

1. Choose the images, channel, labels and ROI scope as for a single run.
   Reserve a whole image, or reserve a patch when data are scarce. A comparison
   requires a holdout. The single-run option for evaluating a training image
   is still available through **Start Retraining**.
2. Open **Compare training runs…** beside **Start Retraining**. Choose the
   family and starting weights, then check the presets and preprocessing methods
   to try. Two presets and two methods add four runs. Leave **Epochs** blank to
   use each schedule. You can also enter a single limit or a comma-separated
   list such as `30, 40, 100`. CellMatchR starts each run from the same
   selected weights. Two inputs and three limits give six separate runs.
3. Click **Add to queue**. Change the weights or family and add more combinations.
   Identical settings enter the queue once. The queue uses the settings it shows,
   batch size 1 and the starting StarDist loss. Comparisons freeze the
   Micro-SAM encoder and train the Micro-SAM2 encoder.
   Single-run advanced overrides do not carry over.
4. Keep **Save only the best model and keep every report** checked to retain only
   the highest-scoring new weights. Clear it to save every successfully trained
   model, including ones whose evaluation fails. Existing models stay in place.
5. Click **Run comparison**. Trials run sequentially, each from the selected
   starting weights. Leave the source images, masks and reviews unchanged.
   More combinations mean longer training. Temporary checkpoints require disk
   space even if you keep only the winner.
6. Open **Open training comparison** below the log. The project’s
   `Training_Reports/Comparison_…` folder contains `comparison.html`,
   `comparison.csv` and `comparison.json`. Each successful evaluation links to
   the individual learning curves, masks and scores. Choose a saved model in
   Step 3 yourself. A comparison leaves the current segmentation settings alone.

The first preprocessing choice follows the current Step 3 setting for the
selected channel. The dialog marks it **Project setting**. For the usual
brightfield setting, CellMatchR automatically inverts the model input so dark
cells appear bright. The original image and intensity measurements stay
unchanged. When saved weights record a different compatible method, Step 6
marks it **Saved model setting**. The project setting stays first. For a
follow-up run, match the method used to train the saved weights unless you
are deliberately testing a change. Fluorescence projects never apply
brightfield inversion.

Changing family restores that family's own choices. When switching from original values to a
family that needs normalized input, the comparison explains the fallback.
You can change the selection before adding runs.

**What to compare first**

Keep the holdout, starting weights and epoch count fixed while comparing
inputs. Train a separate model with each method and use that method for
prediction. Then vary only the epoch count. These are starting points to
check on your own images.

| Family | Brightfield | Fluorescence and confocal | Then compare epoch limits |
|---|---|---|---|
| Micro-SAM | Project setting and percentile scaling at 5 epochs | Mild background subtraction and percentile scaling at 5 epochs | 5, 20 and 100 |
| Cellpose-SAM | Project setting and original RGB at 40 epochs | Original values and mild background subtraction at 40 epochs | 30, 40 and 100 |
| Micro-SAM2 | Project setting and original RGB, or mild CLAHE if the project already uses RGB | Project setting and original values or mild CLAHE | 1, 2 and 4 |
| StarDist | Project setting and percentile scaling at 1 epoch | Percentile scaling and mild background subtraction at 1 epoch | 1, 2 and 5 if the outlines and recall look plausible |

Cellpose-SAM ramps up the learning rate over the first 10 epochs. The
11-epoch short trial checks the setup. In **Comparing epoch limits**, the
report shows the highest F1 and the shortest tested limit within 0.5 percentage
points of that score for each otherwise identical set of runs. This tolerance
helps compare training costs. It does not affect ranking or model selection.
Check the completed and selected epochs as well. Early stopping can result in
the same selected epoch for different limits.

The ranking uses **F1 after training** on the same held-out image or patch.
It matches objects one to one at IoU ≥ 0.5 with Step 3 object filters disabled.
An exact tie goes to the earlier run. Failed or unscored trials have no rank.
Check the change from each starting model, too. Even the highest-ranked
retrained model can be worse than its starting point. Generic Micro-SAM
backbones start with automatic mask generation and gain an automatic decoder
during training. That comparison includes a change in the prediction method.

**Training area and scoring area** can differ. If you train on whole crops
and every validation field has a usable drawn ROI, the primary score uses
only pixels inside those boundaries. The report also gives whole-field F1
from the same predictions. A field means the reserved image or just the
reserved patch, depending on the validation choice. If some boundaries are
missing, the comparison uses whole fields wherever complete references are
available for all images and lists any available ROI scores by image.
ROI-restricted references never supply scores for pixels outside the ROI.
The report identifies mixed review areas and warns about missing slide masks.

Use a separate, fully reviewed image from another subject to check the winner.
Repeatedly choosing settings on the same holdout can overstate performance.
Missing annotations can make correct detections look like false positives.

### Training presets

The star beside **Default training** marks a recommended starting point
for the selected model family and image type. Choose another preset at
any time or change the limits in **Advanced settings**. Entering your own
epoch limits in the comparison window hides the star.

The numbers below are **epoch limits**.
The brightfield pilot used a small set of bulk-corrected images. Fluorescence
and confocal projects use the same limits provisionally. Those limits have
not been validated on reviewed confocal images. Each channel retains its
own compatible Step 3 input. Changing preprocessing does not change the
epoch limit.

| Preset | Micro-SAM | Cellpose-SAM | StarDist (experimental) | Micro-SAM2 | Target learning rate |
|---|---:|---:|---:|---:|---:|
| **Default training** | 20 | 40 | 2 | 2 | `1e-5` |
| **High recall** | 16 | 50 | 1 | 2 | `1e-5` |
| **High precision** | 3 | 15 | 5 | 2 | `1e-5` |
| **Gentle follow-up** | 8 | 11 | 1 | 1 | `3e-6` |
| **Recall follow-up** | 8 | 11 | 1 | 1 | `3e-6` |
| **Precision follow-up** | 8 | 11 | 1 | 1 | `3e-6` |
| **Short trial** | 5 | 11 | 1 | 1 | `1e-5` |

- **Default training** gives each training tile equal weight. Compare F1
  and mask quality with the starting model. A shorter run can do better.
- **High recall** aims to miss fewer cells. Check the number of false
  positives too. **High precision** aims to reduce false positives.
  Check the number of missed cells. For Micro-SAM, Micro-SAM2 and StarDist these
  options also repeat tiles with added cells or rejected objects,
  respectively. Cellpose-SAM uses equal weights for these two initial
  schedules because the pilot compared checkpoints at equal weight.
- **Follow-up** runs use a lower rate. Select the earlier saved model
  yourself. Recall and precision follow-ups repeat the relevant tiles in
  all four families. Try these after new corrections and compare the
  result against the previous model before replacing it.
- **Short trial** checks the setup. The comparison queue skips duplicate
  combinations with identical settings.

**How these limits relate to the upstream trainers**

- [Micro-SAM's training API](https://computational-cell-analytics.github.io/micro-sam/micro_sam/training/training.html)
  defaults to 100 epochs with early stopping after 10 epochs without
  improvement. The pilot's standard run stopped at 20 and selected epoch 9.
  The selected checkpoint depends on the trainer's validation metric, which
  may peak at a different epoch from object F1. CellMatchR freezes the
  encoder by default and uses four objects per batch and two prompt iterations.
- [Micro-SAM2's automatic training API](https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/training/training.html)
  defaults to 100 epochs and a learning rate of `1e-5`. CellMatchR uses
  the same automatic segmentation loss and optimizer settings with shorter
  limits for reviewed tiles. The initial comparison used Base on six
  brightfield training images, one validation image and a separate test
  image. Of the first four epochs, epoch 2 gave the lowest validation loss.
  The focused and follow-up limits are starting points for comparison.
  The trainer keeps the lowest-loss checkpoint. Use **Compare training runs…**
  to check object F1, which can peak at a different epoch.
- [Cellpose-SAM's fine-tuning guide](https://cellpose.readthedocs.io/en/latest/train.html)
  recommends 100 epochs, batch size 1, learning rate `1e-5` and weight decay
  0.1. The pilot's 40-epoch checkpoint scored better on both reserved fields
  than the 100-epoch checkpoint. In Cellpose 4.1.1, the first 10 epochs
  include warm-up. The last 50 epochs of a 100-epoch run include rate decay.
- [StarDist's FAQ](https://stardist.net/faq/#do-you-support-or-recommend-transfer-learning)
  gives no validated duration. The initial rate of `1e-5` follows a
  [maintainer's suggestion](https://github.com/stardist/stardist/issues/172).
  The pilot used only a subset of training tiles. At 20 epochs both
  reserved fields had zero matched objects. Always inspect predicted
  masks before using this family with a new stain.

Use **Show advanced settings** to override a limit or enter several limits
in **Compare training runs**. For example, enter `100` to check the
upstream Micro-SAM or Cellpose-SAM limit. The report marks overridden
schedules **Custom** and records the training settings used.

[Cellpose-SAM normalizes intensities internally](https://cellpose.readthedocs.io/en/latest/api.html).
**Original values** preserves RGB or grayscale values up to that point.
Brightfield inversion changes dark staining into bright signal. Internal
normalization alone does not make this change. Train and predict with the
same input method, and compare methods using separate runs.

The command line accepts the same names with `--preset`, for example
`--preset "High recall"`. Without an explicit input method it uses the
project's compatible channel setting. Explicit epoch, learning rate and
sampling focus values override the corresponding preset values.

A focused preset adds one extra copy of eligible training tiles containing
the relevant corrections. Erased objects need an original mask to locate
them. If all or none of the eligible tiles qualify, the trainer uses equal
weights and records that in the log. Validation tiles never receive extra
weight. Recall and precision are goals to verify on held-out data.

Changing a preset or family resets the single-run epoch count, learning rate
and sample focus. Make any manual adjustments afterward. The validation
choice and segmentation thresholds stay unchanged.

### Advanced settings and devices

Open **Show advanced settings & training comparisons** to adjust a single
training recipe. Use **Compare training runs…** next to **Start Retraining**
to queue multiple settings and compare their F1 scores on the same validation data.
These values affect training, not the masks you have already reviewed.

**Project training tiles** shows the active project's Step 3 tile height, width,
and nominal overlap. A 256 px halo gives 512 px overlap between interior tiles.
As in segmentation, the last tile aligns with the image edge and can overlap
more. Training tiles the reviewed image exports after splitting off held-out data,
including when you add images from other projects. Small exports or holdout regions
keep their native pixels. StarDist pads tiles as needed for its network and
Cellpose-SAM takes its fixed 256 × 256 network crops within the project tiles.
The before/after report also uses the project tile geometry.

For **Micro-SAM2**, the built-in predictor automatically subdivides tiles
[larger than 768 px](https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/util.html).
Fine-tuned weights receive each project tile in one piece, as in training.
When comparing a built-in model to trained weights on large tiles, the
before/after scores reflect both the weight update and this difference in
image scale. Use the same Step 3 tile size when applying the trained model.

**Limit training to the drawn slide ROI** is enabled by default. It blanks
pixels outside the saved outline in training tiles and measures validation
scores inside that outline. With this option on, a missing or ambiguous
slide ROI excludes the affected crop. Restore the matching mask and refresh
the library, or uncheck the option to train on whole crops. In whole-image
mode CellMatchR warns about missing slide ROIs and includes otherwise eligible
crops. This also includes pixels outside the original outlines. Each crop
still needs its image and an edited or verified cell mask. Bulk corrections
can be used without individual labels when no label filter is selected.

Images marked **Fully reviewed · ROI only** are eligible for training inside
their drawn regions. If you uncheck the limit, a yellow warning appears and
CellMatchR excludes those images from whole-image training. To include them,
go back to Step 4, uncheck **Review inside ROI only**, and review the remaining
cells. You can also re-enable the limit to use the completed ROI labels.

| Setting | Meaning and practical effect |
|---|---|
| **Training epochs** | Number of passes through the training routine, from **1–500** for Micro-SAM, Micro-SAM2 and StarDist or **2–500** for Cellpose. More epochs take longer and may help or overfit. The preset sets this first. A **Short trial** is a way to check the setup before committing to a longer run. |
| **Preprocessing** | Image transformation used to prepare training inputs and recorded with the new model for later segmentation. Keep it consistent with the images and segmentation runs you intend to use. The initial value follows the current project's Step 3 preprocessing choice. See the mode table below. |
| **Learning rate** | Size of each weight update. Larger values can change a model faster but may destabilize training; smaller values usually need more time. Enter a value greater than 0 and at most 1, such as `1e-5`. Each preset fills this in automatically. A blank field uses the selected preset's rate. |
| **Batch size** | Number of image patches presented together for a training update. Leave blank for **1**, or enter **1–64**. Larger batches may use more GPU or unified memory. |
| **Training sample focus** | `none` samples tiles without extra weighting. `missed_cells` gives extra weight to tiles containing manually added target cells. `rejected_cells` gives extra weight to tiles containing ARTIFACT or located erasures. This setting applies to training tiles. |
| **Other starting model** / **Browse** | Select a compatible checkpoint outside the dropdown: a **file** for Cellpose, Micro-SAM or Micro-SAM2, a **model folder** for StarDist. This becomes the starting weight source, not the output location. The dropdown is easier for built-in and previously saved models. |
| **StarDist distance loss** | **Model default** keeps the selected model's distance loss. `mae` and `mse` are alternate losses for predicted object distances. This control appears only for StarDist; Cellpose, Micro-SAM and Micro-SAM2 use their built-in training losses. |
| **Keep image encoder frozen** | On by default for Micro-SAM and off for Micro-SAM2. Check it to keep the image encoder weights fixed. Uncheck it to update the encoder too, which can use more memory and may need more varied examples. The page remembers each family's choice separately while you switch models. |
| **Model Manager** | Opens the saved-model list and its training history; see [Manage saved models](#manage-saved-models). |

| Preprocessing mode | What it does | Typical reason to choose it |
|---|---|---|
| `native` | Cellpose-SAM or Micro-SAM2 receives the original channel values or the matched brightfield TIFF, including RGB. | Preserve color and allow the model to apply its own normalization. Restore the original converter export if it is missing or does not match. |
| `local_bg_subtract` | Removes a blurred local background, clips negative values, then rescales intensity. | Fluorescence with uneven background; stronger background removal. |
| `local_bg_subtract_mild` | Uses a broader background estimate before rescaling. | A gentler local background correction. |
| `raw_percentile` | Rescales the original intensity range without local background subtraction. | Preserve image structure when background removal harms it. |
| `tile_clahe_mild` | Rescales intensity, then applies gentle local contrast enhancement. | Low contrast images needing modest local enhancement. |
| `tile_clahe` | Uses stronger local contrast enhancement. | Test only when the mild option still leaves cells hard to see; it can also amplify texture. |
| **Project setting** for standard brightfield (`brightfield_invert` in reports) | Rescales and inverts grayscale intensity automatically for the model. | Dark stained cells on a pale slide-scanner background. The displayed image remains in its original colors. |

The same preprocessing mode is stored with the trained model. For an
apples-to-apples comparison, use the same reviewed examples and validation
image when changing one advanced setting. Training presets do not set an
inference sensitivity threshold; inspect held-out recall and false positives
before changing downstream object filters.

Training is memory intensive. **At least 16 GB of GPU memory or unified Mac
memory is recommended** for a practical retraining workflow; the exact need
depends on the model, image size, project tile size, and batch size. Smaller machines may
need smaller project tiles and batches, or a CPU run that takes much longer. Test a
short run first rather than assuming a model will fit.

| Backend | Native Windows training |
|---|---|
| Cellpose-SAM | NVIDIA GPU if PyTorch detects CUDA; otherwise CPU. |
| Micro-SAM | NVIDIA GPU if PyTorch detects CUDA; otherwise CPU. |
| Micro-SAM2 | Uses the isolated Micro-SAM2 environment on the selected NVIDIA GPU or CPU. |
| StarDist | CPU with the separate TensorFlow 2.16.2 runtime. |

The Windows workflow was smoke-tested from the CLI and GUI: Cellpose-SAM and
Micro-SAM used an RTX 3090. For StarDist GPU training, use a suitable Linux
or WSL2 TensorFlow environment. Native Windows CUDA support ended with
TensorFlow 2.10; see the [TensorFlow installation guide](https://www.tensorflow.org/install/pip).

On a standard installation, select StarDist directly in Step 6. CellMatchR
reuses the separate runtime from segmentation if the main environment lacks
StarDist. The first run may need internet access and additional setup time.
If you already have a compatible StarDist installation in the main environment,
CellMatchR uses it directly.

### Manage saved models

Click **Open Model Library** to see the files. In **Model Manager**, inspect
each model's name, backend, channel, creation date, training rounds, and
recorded epochs. Older model records may show incomplete history. To share
a trained model, select it and click **Export Model…**. Choose a destination,
or choose the receiving computer's `CellMatchR/Models` library directly if it
is accessible. The export contains the checkpoint and the metadata needed
to list and reuse it. To use the export elsewhere, copy the whole exported
folder into that computer's model library and select it in Step 3.
When browsing to a Micro-SAM export manually in Step 3 or Step 6, select
`trained_model.pth`. For Micro-SAM2, select `trained_model.pt`.
Keep `model.json` beside the weights so the preprocessing choice is available.

Deletion requires two confirmations: answer the
warning and then type the exact model name. Deleting a model does not remove
models trained from it, but projects that use the deleted checkpoint will
need another model selected.

## Large Batch Processing

Open **Large Batch Processing** near the bottom of the sidebar to apply the
current project's segmentation and analysis settings to several image folders.
Set up the project and its source images in Steps 1 and 2, configure the model,
channels, and filters in Step 3, and select measurement channels and output
options in Step 5. If a setting is missing, the page links to the step that
needs attention.

Check the filters on representative images from each group before starting.
Changing the stain, tissue, magnification, or imaging settings can affect cell
size and intensity. The folders should use the template project's input format
and channel order.

1. Click **Add Folder…** for an image folder, or **Add Subfolders…** to queue
   folders inside a common parent. For slide scans, use TIFFs already exported
   from the converter in Step 2. You can select a converter's output folder or
   its `exports` folder.
2. Select a row and click **Set ROI Masks…** if that folder has its own masks.
   The app picks up matching converter mask folders automatically when they
   are present. With **Auto** in Step 5, **Use Whole Image** clears the
   selected folders' ROI choice. With **Use ROI**, every queued folder needs
   a mask folder. With **Use whole image**, the setting applies to the
   entire batch and masks are ignored.
3. Click **Run Batch**. CellMatchR segments and analyzes each full folder in
   queue order. Check the status column and batch log for progress. An error
   in one folder appears in the log and the batch continues with the next
   folder. Use **Cancel Batch** to stop the queue and keep results already
   written.

Each run creates a new folder under the template project’s
`Large_Batch_Processing/`. It contains separate CellMatchR projects with their
own `Segmentation/` and `Analysis/` results, plus `batch.log` and
`batch_report.json` for the entire run. The report records each input folder,
its output location, and the outcome. A row set to **Whole image** leaves the
ROI-specific measurements blank. Batch projects start with fresh predictions
and can be opened individually for review and reanalysis in Steps 4 and 5.

## Understand files and outputs

| Project item | Purpose |
|---|---|
| `cellmatchr_project.json` | Project settings and paths; choose this file to reopen the project. |
| `VSI_Converted_TIFF/` (and numbered variants) | Full-resolution slide regions and associated ROI masks. |
| `Segmentation/` (and run variants) | Predicted masks, channel images, QC material, and run information. |
| `_prediction_baseline_chN_*.tif` inside an edited sample | Untouched prediction copied before the first edit made by this version of the editor. It is kept outside the active mask search pattern. |
| `_manual_additions_chN.tsv`, `_manual_deletions_chN.tsv` inside an edited sample | IDs of missed cells you added and model predictions you removed as ARTIFACT. `N` is the channel number. |
| `Validation/` | Validation-stage project output; per-channel decisions are saved as TSV beside prediction files. |
| `Analysis/` (and run variants) | Object tables, combined workbook, and run report. |
| `.analysis_backups/` | Earlier generated analysis results preserved when you approve replacement. |
| `~/CellMatchR/Models/` | Shared fine-tuned model library, available across projects. |

The project may contain multiple conversion, segmentation, and analysis runs.
Use the selectors in Steps 3–5 to keep source crops, masks, human decisions,
and analysis results paired. Do not delete a run until you have confirmed
that no later result depends on it. The exact files inside a run vary by
backend and chosen options.

## Frequently asked questions

### Installation and updates

**Why clone instead of downloading the ZIP?** A clone can be updated with
`git pull`; a ZIP has no Git history and must be downloaded again for each
version. Both can launch the app after platform setup.

**How do I know whether Conda is already installed?** On macOS or Linux,
open Terminal and run `conda --version`. A version number means the command
is available. On Windows, `setup-windows.cmd` installs CellMatchR's own
Conda-compatible runtime, so a separate Conda installation is unnecessary.

**Conda is installed, but Terminal says `command not found`.** Close and
reopen Terminal. If the message remains, Conda may not be initialized for
your shell; use your existing distribution's shell initialization instructions.
Avoid installing a second Conda distribution until you have checked this.

**`environment.yml` was not found. Where should I run the command?** In the
CellMatchR application folder, not in your image or project folder. Run
`pwd` to see your location and `ls environment.yml` to confirm the file is
there. On macOS you can type `cd `, drag the folder from Finder into Terminal,
and press Return.

**Will `git pull` update my existing projects and models?** It updates tracked
application files in the checkout. Projects stored elsewhere and the shared
model library are not part of that checkout. Check `git status` before pulling
if you edited application files locally.

**Why update the environment after `git pull`?** Git updates the code but does
not install its Python dependencies. Run the platform-specific environment
step in [Update an existing Git installation](#update-an-existing-git-installation)
after each pull. If segmentation fails, copy the full traceback from the run
log so the failing step is visible.

**I moved the CellMatchR folder and the launcher stopped working.** Keep the
macOS `.app` inside the checkout. On Windows recreate the shortcut with
`.\setup-windows.cmd -ShortcutOnly`; on Linux rerun
`bash scripts/install_linux_launcher.sh`.

**Can I open an older project?** Choose its `cellmatchr_project.json` in
Step 1. Verify the image input, selected segmentation run, ROI mask folder,
and analysis settings before starting a new run, particularly if folders
have moved or the project was created on another computer.

### Images and regions

**Which LIF mode should I use?** Choose **Confocal** for a confocal Leica
acquisition and **Slide scanner** for a stitched slide. The app checks the
file contents and flags or skips a LIF in the wrong mode.

**Why is a VSI missing its image data?** Check that its matching `_name_`
companion folder is beside the `.vsi` and has not been renamed or separated.

**Do I need to crop a large scan first?** Use the Slide Scanner Converter to
draw named regions. It exports full-resolution TIFFs and matching ROI masks.
An existing TIFF/BigTIFF or Hamamatsu NDPI slide can go through the same region
workflow.

**Why are my Nissl cells treated as a single channel?** Brightfield RGB is
combined into one cell signal, channel `0`, for prediction. The original
color image remains visible for review.

**Why did a file not appear in segmentation?** Check the Step 2 file preview,
file format, LIF classification, input folder, and **Skip subfolders** setting.
The normal scan is the root and one level of subfolders, not an unlimited
recursive search.

### Predictions, correction, and validation

**How do I compare models on the same data?** Run each backend or model on the
same input, keep its separate segmentation output, and select each run in
Steps 4–5. Compare masks on the same human-annotated images and track missed
cells as well as false positives.

**A real cell is missing completely. Can the intensity wizard recover it?**
No. Object filters act on masks that the model already proposed. Lowering a
strict prediction threshold may reveal missed cells; add persistent misses
in **Review Segmented Images** and use them for retraining.

**Why did a correct cell disappear after filtering?** Check minimum size,
maximum size, shape ratio, and intensity/brightness bounds. Set a suspect
filter to `0` to disable it, then rerun a test image. For Cellpose, also check
cell-probability and flow thresholds.

**Can I delete only part of a bad prediction?** **Remove saved objects** marks
the entire touched predicted object for removal on save. Use **Cmd+Z** on
Mac or **Ctrl+Z** on Windows and Linux to undo a stroke before saving.
This prevents a partial fragment from silently
remaining as a cell.

**Why does validation say some objects need review again?** A corrected mask
can change object identity after validation. Refresh validation status and
review the affected objects rather than assuming the earlier decision still
matches the edited mask.

**Do I have to validate before analysis?** Step 4 is optional for basic
analysis. Validation is needed to exclude ARTIFACT objects through the
validation filter or to create reviewed training targets. Check the Step 5
status panel if review is partial.

**Does marking a prediction NO remove it from analysis or training?** No.
YES, NO, and MAYBE are cell labels and are training targets by default. The
analysis validation filter removes ARTIFACT objects. To remove a false
prediction from the masks used in later analysis, use **REMOVE PREDICTED OBJECTS**
in the Step 4 editor and save the mask. To train a model for only one type of
cell, select that label in Step 6; other cell types then become background in
that specialized training run.

### Analysis and training

**Why is the completion line shown when a file failed or lacked a channel?**
The batch can finish while individual files are skipped or fail. The line
reports analyzed, skipped, and error counts; inspect `analysis_errors.log`
and the workbook status rows before using the result.

**What happens when I rerun analysis?** You choose **Yes** to back up and
replace generated results for that selected run, or **No** to cancel. Look
inside `.analysis_backups/` for earlier results.

**Why is colocalization unavailable?** It needs two segmented channels.
Select both channels in Step 3 and choose their masks in Step 5.

**Where is my fine-tuned model?** The default shared folder is
`~/CellMatchR/Models`. Step 6 has **Open Model Library** and a Model Manager.
Saved models appear in the starting-model and future-segmentation dropdowns.

**Can I continue training a fine-tuned model?** Yes. Select that saved model
under **Initialize weights from**, give the new result its own name, and
review held-out predictions after training. The previous checkpoint remains.

**Can I combine corrected images from several projects?** Yes. Use **Add another
project** in Step 6 for each additional `cellmatchr_project.json`, then choose
its run and channel. The image library shows which project each sample came
from. Uncheck any sample that should not enter this training run.

**Why is an image absent from the training library?** Save a mask correction
with the Step 4 editor, or complete individual cell review. Check that each
reviewed object has a saved label and that the raw channel and mask exist in
the selected run. Then click **Refresh image library** and check the log for
skipped samples.

**Can I train while some images are still awaiting review?** Yes. When you
train without selecting cell labels, a saved corrected mask is ready even if
individual cell review is unfinished. Other uncorrected images are skipped.
If you select cell labels, only completed cell reviews qualify. CellMatchR
asks before using only ready images when the chosen runs also contain images
that are not ready.

**What if I leave all cell labels unchecked?** That is the default: every
cell kept in a saved corrected mask or fully verified mask is a training
target. An unverified original prediction that remains in a corrected mask
is assumed to be a cell. To make a model for specific cell types, complete
cell-by-cell review and check one or more labels. Samples with none of the
chosen labels are skipped, and unchosen cell types become background only
in the training copy of the masks. Original masks and decisions stay intact.

**Can I train all selected channels together?** Step 6 trains one channel at
a time. Select another channel and create another named model if needed.

**Which preset should I choose?** Start with **Default training** for a
baseline. If missed true cells matter most, compare **High recall** with the
baseline. Use **High precision** only after checking that it does not lose
real cells. A **Short trial** checks that data and dependencies work.

**How do I know whether a new model is better?** Compare it with the original
model on held-out, human-annotated images. Count true cells found, missed
true cells, and false detections; also inspect mask outlines. Training-set
examples alone cannot establish generalization.

## Troubleshooting by symptom

| Symptom | Check and next action |
|---|---|
| App does not open on macOS | Open the correct `.app` for your macOS version from inside the checkout. Launch `scripts/launch_cellmatchr.command` for a terminal log, or activate `cellmatchr` and run `python scripts/run_cellmatchr.py`. |
| macOS ZIP app reports permission denied | In the checkout, run the `chmod` command below once, then reopen the app. |
| Windows shortcut is missing after moving the checkout | Run `.\setup-windows.cmd -ShortcutOnly` from PowerShell in the checkout. |
| Windows GPU setup is unsuitable or unavailable | Run `.\setup-windows.cmd -Device CPU` for a CPU runtime; expect slower training and prediction. |
| Linux menu entry opens an old checkout | Rerun `bash scripts/install_linux_launcher.sh` from the current checkout; use `bash run-linux.sh` to inspect startup messages. |
| A tiled or compressed TIFF reports that it needs Zarr 3 | [Update the CellMatchR environment](#update-an-existing-git-installation), then reopen the slide. A Git pull alone leaves the installed Zarr version as it was. |
| Channel preview is empty | Confirm the Step 2 input folder, inspect the file list, and check whether a LIF belongs to the other mode. |
| A converted slide run is not the one being segmented | In Step 3 expand **Use a different converted output** and select the intended folder. |
| Masks look sparse or contain many false detections | Test a representative image. Adjust model/Cellpose sensitivity, then inspect object filtering and preprocessing. Compare against human annotations. |
| Segmentation stopped partway through an image folder | In Step 3, select the unfinished run and click **Continue this run**. Inspect the run log for the sample that stopped it. |
| **Run Batch** is disabled | Complete the setup step shown under **Settings from this project** and add at least one image folder. For slide scans, choose the converter's TIFF exports. |
| A folder failed during Large Batch Processing | Open `batch_report.json` to find the folder and check `batch.log` for the error. After correcting it, queue the affected folder for another batch. |
| Analysis has blank or missing-channel rows | Verify both selected channels exist for each sample; see `analysis_errors.log`. |
| Training cannot start | Include eligible corrected or verified masks, resolve outstanding decisions for any selected cell labels, choose a validation approach, and check that the starting model and backend dependencies are installed. A whole-image holdout needs two distinct image fields. The patch or in-sample choice can use one. |
| Training runs out of memory | Reduce batch size or the tile size and halo in Step 3, select a smaller model, or move training to a machine with more GPU/unified memory. |

For the macOS ZIP permission issue, run:

```bash
chmod +x 'CellMatchR (macOS 26 and earlier).app/Contents/MacOS/CellMatchR' \
  'CellMatchR (macOS 27+).app/Contents/MacOS/applet' scripts/launch_cellmatchr.command
```

For a custom Windows runtime, use the shortcut generated after setting
`CELLMATCHR_WINDOWS_RUNTIME` during setup. For a custom Linux or macOS prefix,
set the corresponding environment variable and rerun setup to refresh the
path used by the desktop launcher.

When reporting a reproducible issue, include your platform, file format,
chosen backend/model, the relevant step's log, and a small example image if
it can be shared. For a Windows setup failure, share the `CellMatchR-setup-*.log`
file printed at the start of the install, along with `setup-paths.txt` if it
was created. Remove identifying or sensitive data before sharing a log,
project configuration, or raw image.

## Command-line reference

The app is the simplest way to choose runs and review images. The same
segmentation, analysis, and retraining modules can also be run in a terminal
or by a coding assistant. Open a terminal as described in
[Where to type the commands](#where-to-type-the-commands), enter the cloned
`CellMatchR-app` folder, and confirm that `environment.yml` is there. Paths
below are examples; replace them with the full paths on your computer.

**macOS:** Run `conda activate cellmatchr` after entering the app folder.
**Linux:** Run `conda activate "$PWD/../CellMatchR-linux-env"` if you used the
default Linux install path. For the same library and model-cache setup as
the Linux app launcher, then run:

```bash
export QT_API=pyqt5
export PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MICROSAM_CACHEDIR="${MICROSAM_CACHEDIR:-$CONDA_PREFIX/model-cache/micro-sam}"
export CELLPOSE_LOCAL_MODELS_PATH="${CELLPOSE_LOCAL_MODELS_PATH:-$CONDA_PREFIX/model-cache/cellpose}"
```

On macOS or Linux, verify the Python environment and inspect the options:

```bash
pwd
ls environment.yml
python -c "import sys, cellmatchr; print(sys.executable); print(cellmatchr.__file__)"
python -m cellmatchr.segmentation --help
python -m cellmatchr.analysis --help
python -m cellmatchr.retraining --help
```

The printed package path should be inside this checkout. If it points to a
different installation, enter the intended app folder and select its
environment before running a job. `--help` is safe: it shows options without
processing images.

**Windows PowerShell:** Enter the cloned app folder first. Windows setup puts
the environment in `C:\CellMatchR` by default; use the installed runtime for
each CLI command:

```powershell
$runtime = "$env:SystemDrive\CellMatchR"
$mamba = "$runtime\Library\bin\micromamba.exe"
$prefix = "$runtime\CellMatchR-win-env"
$env:MAMBA_ROOT_PREFIX = $runtime
& $mamba --no-rc run --prefix $prefix python -c "import sys, cellmatchr; print(sys.executable); print(cellmatchr.__file__)"
& $mamba --no-rc run --prefix $prefix python -m cellmatchr.retraining --help
```

For segmentation and analysis, `--config` is the only direct CLI option. It
points to a JSON file with the same settings the app saves in a project's
`cellmatchr_project.json`. The default `~/.cellmatchr/config.json` reflects
the **last** app session, so do not assume it points to the project you intend
to process. Make a separate copy of your project config for CLI work and
inspect these fields before running:

| Module | Settings to check in the copied config |
|---|---|
| Segmentation | `input_type`, `input_root_folder`, `output_root_folder` (the chosen segmentation run folder), `seg_channels` (such as `"0,1"`), `seg_backend`, `seg_model_type` for Micro-SAM or `seg_microsam2_model` for micro-SAM2, `seg_preprocess_mode`, `seg_resume`, `seg_dry_run`, and `seg_test_run`. For a custom checkpoint use `seg_custom_model_path`, `seg_microsam2_model_path`, `seg_cellpose_model_path`, or `seg_stardist_model_path` for its corresponding backend. |
| Analysis | `ana_microsam_output_root` (the segmentation run to read), `output_root_folder` (the analysis folder to write), `ana_red_channel`, and `ana_pv_channel`. Pass `--use-saved-reviews` to match app analysis and use saved individual decisions per image, including partial reviews. Existing commands keep their previous `apply_partial_validation` behavior. |

On macOS/Linux, one way to prepare a config is:

```bash
cp "/absolute/path/to/MyProject/cellmatchr_project.json" "/absolute/path/to/MyProject/cli-config.json"
```

Open `cli-config.json` in a text editor, check the paths and settings above,
and set `"seg_dry_run": true` and `"seg_test_run": false` for a first
segmentation check. Then run:

```bash
python -m cellmatchr.segmentation --config "/absolute/path/to/MyProject/cli-config.json"
```

The dry run lists the planned samples and channels without making masks.
For micro-SAM2, set `"seg_backend": "microsam2"` and
`"seg_microsam2_model": "hvit_b_cells"`. Brightfield uses `"input_type": "vsi"`,
`"slide_signal_type": "brightfield"`, and `"seg_channels": "0"` with the
converted TIFFs as input. To use a fine-tuned Micro-SAM2 model, set
`seg_microsam2_model_path` to the full path of the trained `.pt` and
`seg_microsam2_preprocess_mode` to its training input. Clear the path
to return to the built-in model.
When the plan is correct, set `"seg_dry_run": false` in the copied config
and run the command again. Use a new output folder for a new segmentation
run; `seg_resume` is for continuing the same run. To analyze that run, set
the analysis paths and channels in the copied config, then run:

```bash
python -m cellmatchr.analysis --config "/absolute/path/to/MyProject/cli-config.json"
```

Analysis writes the combined workbook and `analysis_errors.log` to its
output folder. A CLI run does not show the app's **Replace analysis results?**
dialog, so choose an empty analysis folder or preserve the existing results
before rerunning. On Windows, make the copy and run the same module through
the installed runtime, for example:

```powershell
Copy-Item "C:\path\to\MyProject\cellmatchr_project.json" "C:\path\to\MyProject\cli-config.json"
# Check and edit cli-config.json before running this command.
& $mamba --no-rc run --prefix $prefix python -m cellmatchr.segmentation --config "C:\path\to\MyProject\cli-config.json"
```

Retraining takes arguments directly instead of `--config`. This short trial
trains Micro-SAM from the built-in `vit_b_lm` weights using channel 1 of an
existing `Segmentation` run. It needs at least two corrected or fully verified images for
the automatic holdout; replace the project path, run name, and channel with
your own:

```bash
python -m cellmatchr.retraining \
  --project "/absolute/path/to/MyProject" \
  --seg-run "Segmentation" \
  --channel 1 \
  --backend microsam \
  --base-model vit_b_lm \
  --model-name "Corrected masks trial" \
  --epochs 5 \
  --validation-mode automatic
```

With **no `--cell-label` option**, every remaining cell in a saved corrected
mask or fully verified mask is a target. Erased predictions and ARTIFACT are
background. For a specialized model, complete individual cell review, then
add `--cell-label YES` or repeat the option, for example
`--cell-label YES --cell-label MAYBE`. Only the named labels are targets; other
valid cell types become background in the temporary training masks. Images
with no selected target label are skipped. The source masks and review files
are not changed. The training report records the selected labels.

If the run also contains uncorrected, unverified images, the CLI stops before
training. Add `--allow-completed-only` to use ready images and skip the rest;
the app asks this as a Yes/No question. With `--cell-label`, corrected images
without completed cell reviews also count as not ready. For a single usable
image, use `--validation-mode training_image`
for an in-sample check, but that score does not measure performance on new
images. See [Choose a validation approach](#choose-a-validation-approach)
before judging a model. Training saves a **new** model under
`~/CellMatchR/Models` and a report under the project's `Training_Reports`;
the starting model remains available. On Windows, use the same retraining
arguments after the PowerShell command prefix shown above, written on one
line or with PowerShell line continuations.

For a coding assistant, provide the app checkout, project folder, exact
segmentation run, channel, model family, selected cell labels (if any), and
whether completed images only are acceptable. Ask it to inspect `--help` and
the copied config's input/output paths before launching a long job. The GUI
launchers also set model-cache paths; if a CLI result differs from the GUI,
compare the Python environment, model path, preprocessing, and cache paths.
