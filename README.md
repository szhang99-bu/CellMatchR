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
Selection Wizard models. Setting up the separate Micro-SAM2 environment for
segmentation and retraining can take 10 minutes or longer on its own.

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
3. Optional for a Git installation on `main` from the HTTPS link above. Run
   `.\setup-windows.cmd -DesktopShortcut` in PowerShell to create or replace
   **CellMatchR** on your desktop. This shortcut checks GitHub for published
   code updates on launch. [How desktop updates work](docs/usage.md#windows-desktop-updates)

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

The optional Windows desktop shortcut can apply code updates automatically.
If the Windows dependencies change, follow the full upgrade instructions below.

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

1. **Create a project** and choose where its named output folder will go.
2. **Select images.** Use **Confocal** to read images directly. Use **Slide scanner**
   to draw and name regions in a VSI, Leica slide-scanner LIF, tiled Zeiss CZI,
   Hamamatsu NDPI, TIFF, or BigTIFF. Each hand-drawn region exports a
   full-resolution TIFF crop and a matching full-resolution mask.
3. **Segment** the channels you want to measure. Choose **micro-SAM2** to try
   the newer models. For Nissl, use **Brightfield stain** and start with
   `hvit_b_cells`. Fresh setup prepares this default model, and the first run
   fetches any missing weights. On an Intel Mac, choose Micro-SAM or Cellpose-SAM.
   [Model guide](docs/usage.md#step-3-segment-cells)
4. In **Review Segmentation**, use **Bulk Review** to correct whole images,
   then **Individual Object Review** for per-cell decisions. For drawn slide
   regions, **Review inside ROI only** starts checked and includes cells touching
   the boundary. Uncheck it to review the entire crop. In the bulk editor,
   press **Tab** to cycle brush colours for touching cells, **T** to switch
   between adding and removing cells, or **H** to toggle predictions. Enable
   **Show dotted grid** to track coverage. Hold **Z** in the ROI Verifier
   to hide outlines until you release it. [Review guide](docs/usage.md#step-4-correct-and-validate-predictions)
5. In **Analysis**, choose which images and ROI measurements to include. Set
   **Region for all images** to **Auto**, **Use ROI**, or **Use whole image**. For
   multichannel segmentation, you can add more than one IoU comparison.
   **Cell labels** lets you measure all cells, one label or combinations
   such as **YES + MAYBE**. Both workbooks include a **Cell counts** sheet
   that lists excluded artifacts separately.
   Click the circled **?** beside **What to extract** for the
   [measurement reference](docs/usage.md#measurement-reference) with units,
   examples and CSV column names.
   Click **Run Analysis** to generate per-object tables, Excel summaries, and
   an HTML report. [Analysis guide](docs/usage.md#step-5-analyze-results)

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
   from other projects and exclude images from this run. Previews load in the
   background. A grey image with **!** means individual review is incomplete.
   Training and validation use the active project's Step 3 tile size and halo.
3. Choose how to check the result. **Reserve one whole image** is recommended
   when you have at least two corrected images. Click **Start Retraining**, then
   compare the starting and retrained models in **Training result** below the log.
   Check F1, precision, recall, mask overlap, missed cells and false positives.
   **Open detailed retraining report** shows the learning curve, settings,
   overlays and how many manually added cells each model found. **Open report
   folder** gives you the overall and per-image scores in `validation_metrics.csv`.

For **Micro-SAM2**, start with **hvit_b_cells** and **Default training**.
Step 6 trains the automatic cell segmenter in the same isolated environment
as Step 3. An existing installation checks for missing training dependencies
on first use. Select the saved **.pt** model in Step 3 to segment new images
or in Step 6 to continue training.

To test several models, reserve an image or patch and choose **Compare training
runs…**. Queue combinations of starting weights, family-specific presets and
preprocessing methods. CellMatchR ranks them by held-out F1 and keeps every
report. By default it saves only the best new model.
[Compare training runs](docs/usage.md#compare-training-runs)

The new model is saved separately in the shared CellMatchR model library and
can be selected for later training or segmentation in any project. See the
[detailed Step 6 guide](docs/usage.md#step-6-retrain-a-model) for every control,
advanced setting, validation choice, and result.

## Install a plugin

1. Open **Plugin Manager…** near the bottom of the left sidebar and click **Install…**.
2. Choose a `.whl` file from a plugin author you trust. After it appears in the list,
   select it and click **Enable**.
3. Open the **Slide Scanner** converter from Step 2. In **ROI Editor**, select the
   plugin and click **Open tool**. Exit and relaunch an open converter to apply changes.

[Using plugins, including updates and Atlas Match](docs/usage.md#work-with-plugins) ·
[Plugin design and development guide](docs/plugin-development.md)
