"""Offline reference for the Step 5 output and matched-object pickers."""

from dataclasses import dataclass

from .analysis_measurements import METRICS, SLIDE_AXES


@dataclass(frozen=True)
class MetricHelp:
    summary: str
    units: str
    calculation: str
    example: str


MEASUREMENTS = {
    "area": MetricHelp(
        "Counts the pixels belonging to one object.",
        "Square pixels (px²)",
        "Each included pixel contributes one. Holes and pixels outside a clipping boundary contribute "
        "nothing. Area is independent of brightness. To convert to µm², multiply by the physical width "
        "and height of one pixel in the measured image.",
        "An object covers 200 pixels. At 0.5 µm per pixel in both directions its area is "
        "200 × 0.5 × 0.5 = 50 µm². The CSV stores 200."),
    "mean": MetricHelp(
        "Gives the average brightness of the pixels inside one object.",
        "Gray levels",
        "Add the finite intensities and divide by the number of finite pixels. Every pixel has "
        "equal weight. A few unusually bright pixels can raise the mean. Compare the median if "
        "you want to know whether the brightness is typical across the object.",
        "For values 2, 2, 4 and 12 the mean is 5. Doubling the area with the same mix of values "
        "leaves the mean at 5 and doubles the integrated density."),
    "min_max": MetricHelp(
        "Reports the darkest and brightest pixel values inside each object.",
        "Gray levels",
        "The minimum and maximum are the smallest and largest finite intensities. A single hot "
        "pixel can set the maximum. An image summary averages the individual minima and maxima "
        "separately.",
        "Values 2, 2, 4 and 12 give a minimum of 2 and a maximum of 12. If a second object "
        "has a maximum of 20, the image average of the maxima is 16."),
    "std": MetricHelp(
        "Describes how much pixel brightness varies within one object.",
        "Gray levels",
        "CellMatchR uses the sample standard deviation. It sums the squared differences from the "
        "object mean, divides by n − 1 and takes the square root. A single finite pixel returns "
        "0. This measures variation among pixels within an object.",
        "Values 2, 4 and 6 have a mean of 4 and a standard deviation of 2. Values 4, 4 and 4 "
        "have the same mean and a standard deviation of 0."),
    "median": MetricHelp(
        "Gives the middle brightness after sorting the object's pixel values.",
        "Gray levels",
        "With an even number of finite pixels, take the mean of the two middle values. The median "
        "is useful when a few bright puncta or dark defects pull the mean away from the typical pixel.",
        "For 2, 2, 4 and 12 the middle pair is 2 and 4, so the median is 3. Raising 12 to 120 "
        "still gives a median of 3."),
    "mode": MetricHelp(
        "Finds the exact pixel value that occurs most often.",
        "Gray levels",
        "CellMatchR counts exact values without grouping them into bins. The smallest tied value "
        "wins. With floating-point images, most values may be unique. In that case the mode "
        "can be a poor estimate of typical brightness.",
        "For 2, 2, 4 and 12 the mode is 2. For 2, 2, 4 and 4 both values occur twice, so "
        "CellMatchR reports 2."),
    "density": MetricHelp(
        "Adds all pixel intensities inside one object to measure total signal.",
        "Sum of gray values (gray levels × pixels)",
        "This is the raw sum of finite intensities. It equals the mean times the number of finite "
        "pixels. Both object size and brightness affect it. Step 5 applies no extra background "
        "correction or physical area calibration.",
        "Values 2, 2, 4 and 12 sum to 20. Two cells can both average 5 gray levels, yet the "
        "one with twice as many pixels has twice the integrated density."),
    "centroid": MetricHelp(
        "Locates the geometric center of the object, giving every pixel equal weight.",
        "Pixel coordinates, Y then X",
        "Average the row and column positions separately. Coordinates start at (0, 0) in the "
        "upper left of the saved image or crop. Y increases downward and X to the right. The "
        "center can lie outside a curved or ring-shaped object.",
        "Two pixels at (Y, X) = (4, 6) and (4, 7) have centroid (4, 6.5), regardless of brightness."),
    "center_of_mass": MetricHelp(
        "Locates the center of the signal by weighting each pixel by its intensity.",
        "Pixel coordinates, Y then X",
        "For each coordinate, sum position × intensity and divide by total intensity. The origin "
        "is the top left of the saved image or crop. Zero total gives blank coordinates. Negative "
        "values can move the result outside the object.",
        "Two pixels at (4, 6) and (4, 7) have values 1 and 3. The centroid is (4, 6.5), "
        "but the brighter right pixel moves the center of mass to (4, 6.75)."),
    "perimeter": MetricHelp(
        "Estimates the length of the object's boundary.",
        "Pixels (px)",
        "The four-neighbor contour estimator follows border pixel centers. Holes and edges created "
        "by clipping can affect the length. Tiny or very thin objects can have unstable perimeter "
        "estimates, including zero for a single pixel.",
        "A filled 3 × 3 square has nine pixels of area. Its border pixel centers span two pixels "
        "per side, giving a perimeter of 8 px."),
    "bounds": MetricHelp(
        "Finds the smallest upright rectangle that contains the object.",
        "Pixel coordinates and lengths (px)",
        "Top Y and left X are the smallest included row and column indices, starting from zero. "
        "Height and width include both end pixels. The rectangle stays parallel to the image "
        "axes and can contain background.",
        "An object spanning rows 10–14 and columns 20–27 has top Y 10, left X 20, height 5 "
        "and width 8. Its bounding box covers 40 pixels even if the object fills only part of it."),
    "ellipse": MetricHelp(
        "Summarizes the object's length, width and orientation with an equivalent ellipse.",
        "Full axis lengths (px) and orientation (degrees)",
        "The ellipse has the same normalized second central moments as the mask. These describe "
        "how pixels spread around the centroid. The long and short axes are full diameters. "
        "The angle is measured from the vertical row axis, from −90° to +90°. Near-circular "
        "objects have an unstable direction.",
        "A vertical elongated object has an angle near 0°. A horizontal one is near ±90°. "
        "An ellipse with 20 px and 8 px axes has an aspect ratio of 2.5."),
    "shape": MetricHelp(
        "Reports circularity, aspect ratio, roundness and solidity for each mask.",
        "Four dimensionless ratios",
        "Let A be area, P perimeter, L the major axis length and S the minor axis length.\n\n"
        "Circularity = min(1, 4πA / P²). A long or irregular border lowers this value.\n\n"
        "Aspect ratio = L / S. Values near 1 indicate similar axis lengths.\n\n"
        "Roundness = 4A / (πL²). Elongation tends to lower it.\n\n"
        "Solidity = A / convex hull area. The hull spans indentations and holes. A smaller "
        "ratio indicates more empty space within that hull. Zero denominators give blanks.",
        "An object with area 80 px² and a convex hull of 100 px² has solidity 0.8. "
        "A long, smooth object can have high solidity and low circularity."),
    "feret": MetricHelp(
        "Measures the longest straight span across the object.",
        "Pixels (px)",
        "CellMatchR finds the greatest distance between two points on the contour of the convex "
        "hull, the tight convex outline enclosing the object. For a one-row or one-column mask "
        "it uses the bounding rectangle's diagonal.",
        "On a curved fiber, the straight span across its ends can be much shorter than the "
        "distance along the fiber. This output measures extent."),
    "skewness": MetricHelp(
        "Describes whether the intensity distribution has a longer bright or dark tail.",
        "Dimensionless",
        "Subtract the mean from each finite intensity and divide by the population standard "
        "deviation to get z. Skewness is the mean of z³. Positive values indicate a brighter "
        "tail and negative values a darker tail. Uniform intensities give a blank.",
        "A mostly dim cell with a few very bright puncta can have positive skewness. "
        "The value alone cannot tell you where the puncta are."),
    "kurtosis": MetricHelp(
        "Describes how strongly extreme pixel intensities influence the distribution.",
        "Dimensionless",
        "Standardize finite intensities using the population standard deviation. Excess "
        "kurtosis is the mean of z⁴ minus 3. The normal distribution has a reference value of 0. "
        "Uniform intensities give a blank. Both this and skewness can vary greatly in small ROIs.",
        "A small number of very bright or very dark pixels can raise excess kurtosis. "
        "Check the image for genuine puncta, saturation or noise before interpreting the result."),
}


# Each topic has a navigation title and an ordered set of short sections.
TOPICS = {
    "outputs": ("Choosing outputs", (
        ("How do I count objects?",
         "Every selected output includes a count automatically. Keep the defaults for a count per "
         "predicted channel. Open the Summary sheet in combined_analysis_summary.xlsx and look "
         "for the column ending in _count for that output."),
        ("Which pixels define an object?",
         "Channel 1 ROI uses each Channel 1 mask ID. Intersection keeps pixels present in every "
         "selected mask. Union keeps pixels present in at least one. In a combination, pixels "
         "touching along an edge or corner form one region with a new ID. A union can merge cells."),
        ("Which channel supplies the values?",
         "Under “Measure intensity on”, choose the saved image to sample. For example, select "
         "Channel 1 ROI and Channel 4 to measure a second marker inside each Channel 1 object. "
         "Channel 4 only needs a saved image. Geometry uses the mask alone."),
        ("Which cells are measured?",
         "Choose All, a single label or a group. The Cell labels topic explains how the selection "
         "affects measurements and where to find the full breakdown for each image."),
        ("What gets saved?",
         "Click “Add or update output” for each combination. If the ROI source, cell labels and intensity channel "
         "match an existing row, that row is replaced. Double-click a row to edit it. Only rows in Selected outputs are "
         "scheduled. Defaults measure area, mean, minimum and maximum on each predicted channel itself."),
        ("How to use this guide",
         "Select a measurement on the left for its calculation, units, worked example and CSV "
         "columns. You can keep this window open while setting up Analysis."),
    )),
    "labels": ("Cell labels", (
        ("What does All include?",
         "All measures every cell in the analysis region, including unlabeled cells. CellMatchR "
         "excludes ARTIFACT from cell totals, measurements and IoU and reports it separately."),
        ("Do I need to add each label to get counts?",
         "No. Every image gets a total and counts for YES, NO, MAYBE, custom labels and unlabeled "
         "cells. Each source cell counts once per channel and region, even if you add several outputs."),
        ("When should I choose a label?",
         "Choose a label or group to restrict a measurement. With 12 YES, 5 NO, 3 MAYBE and 2 unlabeled "
         "cells, All measures 22 cells. YES + MAYBE measures 15. Both give the same full breakdown. "
         "Earlier labels remain available after you rename a button."),
        ("Where are the counts?",
         "Open the Cell counts sheet in combined_analysis_summary.xlsx for each image or "
         "project_analysis_summary.xlsx for totals. Each image’s *_summary.csv also includes its counts."),
        ("Which label belongs to each object?",
         "Open *_measurements.csv in the image’s analysis subfolder under Segmentation. "
         "The cell_labels column shows the selected group. The decision beside roi_id gives "
         "the ROI’s saved label or Unlabeled, even when you measure another channel’s intensity."),
        ("What if I combine channels?",
         "Unions and intersections filter each source before combining masks. The decision lists "
         "each contributing channel, object ID and label. IoU considers all cells remaining after "
         "artifact removal and reports both decisions for each match."),
    )),
    "pixels": ("Regions and intensity", (
        ("Region for all images",
         "Auto clips slide crops to the drawn boundary. An additional tissue mask flags whole "
         "objects by rounded centroid or any overlapping pixel. Use ROI clips objects to the "
         "selected region, intersecting both boundaries when present. Use whole image ignores "
         "both boundaries within the saved image or crop."),
        ("What happens at an edge?",
         "An object with 80 of 100 pixels inside a clipping boundary contributes 80 pixels. "
         "The clipped mask determines all measurements and matching. A single-channel ID counts "
         "once while any pixels remain, even if clipping separates the remaining pieces."),
        ("Image values",
         "Step 5 samples the original split channel after any Z projection. Model preprocessing "
         "and display contrast do not affect the readings. Brightfield channel 0 measures "
         "grayscale brightness, so darker stain gives lower values. Compare images acquired "
         "with consistent exposure, gain and bit depth."),
        ("Missing values",
         "Intensity measurements ignore NaN and infinite values. With no finite pixels, intensity "
         "fields are blank. Geometry still uses all included mask pixels."),
    )),
    "iou": ("IoU matching", (
        ("Which objects match?",
         "Intersection over union (IoU) = shared pixels / pixels in either object. An 80-pixel "
         "object and a 60-pixel object sharing 40 pixels have a union of 100 and IoU of 0.40. "
         "They qualify at a minimum of 0.35 or 0.40."),
        ("One-to-one matching",
         "Pairs must share at least one pixel, even at a threshold of zero. CellMatchR takes the highest available "
         "IoU first and skips pairs that reuse either object. Ties use ascending label IDs. "
         "Each channel pair is evaluated separately. Counts only clears the optional measurements."),
        ("Where intensity comes from",
         "“Each object’s own channel” uses each partner’s image. Select Channel 4 to sample Channel 4 "
         "twice, once inside each partner’s mask. In the example above that means 80 and 60 pixels. "
         "Choose an Intersection output instead to measure only the 40 shared pixels."),
        ("Reading the matches",
         "Each *_iou_ch1_ch2_matches.csv row contains both object IDs, decisions and areas, intersection, union, "
         "iou and match_rank. For example, ch1_matched_mean_intensity_ch4 is the Channel 4 mean "
         "inside the matched Channel 1 object. The image summary averages each measurement over "
         "accepted pairs. No IoU found means zero accepted pairs. Their measurements stay blank."),
    )),
    "files": ("Counts and files", (
        ("Where is the count?",
         "Open the Summary sheet in Analysis/combined_analysis_summary.xlsx. For Channel 1 ROI "
         "measured on Channel 1, channel_1_roi_intensity_ch1_count gives the number of objects "
         "in each image. The project workbook shows the total across images. For an area-only "
         "output, look for channel_1_roi_count."),
        ("What counts as one object?",
         "Each remaining mask ID or connected region counts once per output. The Cell counts sheet "
         "in both workbooks counts source IDs once per channel and region, with a separate tally for "
         "excluded artifacts. Groups can share cells. Avoid adding their counts together."),
        ("One row per object and output",
         "Open the sample’s analysis subfolder in Segmentation. In *_measurements.csv, filter "
         "measurement first, then use roi_source, roi_id and intensity_channel. cell_labels gives the "
         "requested group. decision gives the saved label or the contributing objects’ labels. inside_roi can "
         "be blank when no boundary applies. Blank metrics can also belong to a different output."),
        ("One row per image",
         "In Analysis/combined_analysis_summary.xlsx, _count includes all measured objects for "
         "the output. _in_roi_count covers the region subset. _average_ gives each object with "
         "a value equal weight. Check analysis_status and unavailable_outputs before treating "
         "an empty field as a result."),
        ("One row per project measurement",
         "In Analysis/project_analysis_summary.xlsx, each image with a value gets equal weight. "
         "If two image means are 10 and 30, mean_per_image is 20 even when one image has many "
         "more objects. Only count columns have a total_across_images."),
    )),
}


def guide_sections(key):
    """Use the actual export schema for field names in the guide."""
    if key in TOPICS:
        return TOPICS[key]
    title, columns, intensity = METRICS[key]
    note = MEASUREMENTS[key]
    source = "Selected intensity channel" if intensity else "ROI geometry"
    sections = [
        (source, note.summary),
        ("Units", note.units),
        ("Calculation and interpretation", note.calculation),
        ("Example", note.example),
        ("Object CSV columns", "\n".join(columns)),
    ]
    positions = [f"slide_{col}" for col in columns if col in SLIDE_AXES]
    if positions:
        sections.append(("Slide scanner crops",
                         "The original coordinates start at the crop’s top left. These additional columns "
                         "start at the top left of the full-resolution slice. CellMatchR adds the crop "
                         "offset to each position. If the offset cannot be verified, these fields stay blank."))
        sections.append(("Whole-slice CSV columns", "\n".join(positions)))
    return title, tuple(sections)
