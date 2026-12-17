"""Map the cortical areas of the schematic mouse_brain.png onto the video frame (approximate).

mouse_brain.png is Figure 1 of de Fonseca et al.: the right hemisphere seen from above, anterior at the top,
with 12 colour-coded areas. The video has no skull landmarks, so the areas are placed by fitting the outline
of the coloured part of the schematic onto the outline of the brain in the video:
    1. label every schematic pixel with the area of the closest legend colour (after removing the
       semi-transparent white rectangle drawn over the electrodes); the borders, electrode circles and
       numbers in between are given the label of the nearest area
    2. brain mask of the video, with the same rule as make_video_dataset.py
    3. fit an affine transform (scale, rotation, shear, shift) that makes the two outlines overlap best
    4. warp the labels into the 384 x 241 video frame (nearest neighbour)
This assumes the video shows the right hemisphere with anterior at the top, as the schematic does; check
results/brain_areas.png and confirm the orientation before trusting the area names.

Writes Data/brain_areas.txt (384 x 241 area numbers, -1 outside the areas; the names are in the header),
which make_video_dataset.py --areas uses, and the check figure results/brain_areas.png.

Usage:
    python brain_areas.py "Example data pre-processing/sleep_video_half1.mat"
"""
import argparse

import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage, optimize, spatial

AREAS = ["secondary motor/cingulate", "primary motor", "primary sensory", "medial parietal association",
         "lateral parietal association", "posterior parietal association", "medial secondary visual",
         "retrosplenial", "primary visual", "lateral secondary visual", "auditory", "secondary sensory"]
VEIL_BOX = (1756, 5046, 3306, 6296)  # rows and columns of the white rectangle in mouse_brain.png
VEIL = 0.52  # its opacity: inside it a colour c is drawn as (1 - VEIL) c + VEIL white
STEP = 5  # work on every 5th pixel of the 10834 x 7163 schematic

p = argparse.ArgumentParser()
p.add_argument("video", help="a sleep_video_half*.mat file, for the brain outline")
p.add_argument("--image", default="mouse_brain.png", help="the schematic (default: mouse_brain.png)")
p.add_argument("--min-std", type=float, default=0.01, help="as in make_video_dataset.py (default: 0.01)")
args = p.parse_args()

# 1. Schematic -> area labels
Image.MAX_IMAGE_PIXELS = None  # the schematic is larger than PIL's safety limit
img = np.asarray(Image.open(args.image).convert("RGB"), dtype=float) / 255
r0, r1, c0, c1 = VEIL_BOX
img[r0:r1, c0:c1] = np.clip((img[r0:r1, c0:c1] - VEIL) / (1 - VEIL), 0, 1)
img = img[::STEP, ::STEP]
h, w, _ = img.shape

colours, labels = [], []
for k in range(len(AREAS)):  # legend swatches, top to bottom
    y = int((0.0447 + 0.0802 * k) * h)
    swatch = img[y - 15:y + 15, int(0.664 * w):int(0.681 * w)].reshape(-1, 3)
    colours.append(swatch)
    labels += [k] * len(swatch)
body = img[int(0.2 * h):int(0.8 * h):5, int(0.02 * w):int(0.29 * w):5].reshape(-1, 3)  # uncoloured hemisphere
colours += [body, np.ones((1, 3)), np.zeros((1, 3))]  # and white, black: no area
labels += [-1] * (len(body) + 2)
brain = img[:, :int(0.62 * w)]  # leave out the legend
_, nearest = spatial.cKDTree(np.concatenate(colours)).query(brain.reshape(-1, 3))
raw = np.array(labels)[nearest].reshape(brain.shape[:2])

areas = np.full(raw.shape, -1)
for k in range(len(AREAS)):  # drop specks: anti-aliased edges, the rectangle's lines, the red crosses
    m = ndimage.binary_opening(raw == k, iterations=2)
    pieces, n = ndimage.label(m)
    size = ndimage.sum(m, pieces, range(1, n + 1))
    areas[np.isin(pieces, 1 + np.flatnonzero(size >= 2000))] = k
region = ndimage.binary_fill_holes(ndimage.binary_closing(raw >= 0, iterations=15))
pieces, n = ndimage.label(region)
region = pieces == 1 + np.argmax(ndimage.sum(region, pieces, range(1, n + 1)))  # the hemisphere, not the crosses
_, (iy, ix) = ndimage.distance_transform_edt(areas < 0, return_indices=True)
areas = np.where(region, areas[iy, ix], -1)  # gaps between areas get the nearest area

# 2. Brain mask of the video (as in make_video_dataset.py)
video = next(iter(h5py.File(args.video, "r").values()))  # stored N x W x H
sample = np.stack([video[k].T for k in np.linspace(0, video.shape[0] - 1, 50, dtype=int)])
mask = np.any(sample != 0, axis=0) & (sample.std(axis=0) >= args.min_std)
H, W = mask.shape

# 3. Affine fit: video pixel v -> schematic pixel A (v - centre of the video brain) + centre of the region + t.
# Start from matching the spread of the two shapes, then minimise the difference of the blurred masks.
rs, cs = np.nonzero(region)
rv, cv = np.nonzero(mask)
centre = np.array([rs.mean(), cs.mean()])
rr, cc = np.mgrid[:H, :W]
pix = np.stack([rr.ravel() - rv.mean(), cc.ravel() - cv.mean()])


def warp(prm, image, order):
    q = prm[:4].reshape(2, 2) @ pix + (centre + prm[4:])[:, None]
    return ndimage.map_coordinates(image, q, order=order, cval=-1 if order == 0 else 0).reshape(H, W)


prm = np.r_[rs.std() / rv.std(), 0, 0, cs.std() / cv.std(), 0, 0]
for sigma in [8, 3]:  # coarse, then fine (video pixels)
    target = ndimage.gaussian_filter(mask.astype(float), sigma)
    source = ndimage.gaussian_filter(region.astype(float), sigma * prm[0])
    prm = optimize.minimize(lambda q: ((warp(q, source, 1) - target) ** 2).mean(), prm, method="Powell").x
fitted = warp(prm, region.astype(float), 0) > 0.5
print(f"Affine fit: A = {prm[:4].round(3)}, outline overlap (IoU) = {(fitted & mask).sum() / (fitted | mask).sum():.2f}")

# 4. Labels in the video frame
frame = warp(prm, areas.astype(float), 0).astype(int)
np.savetxt("Data/brain_areas.txt", frame, fmt="%d", header=", ".join(f"{k} = {a}" for k, a in enumerate(AREAS)))
for k, a in enumerate(AREAS):
    print(f"{k:2d} {a:30s} {(frame == k).sum():6d} px in the frame, {((frame == k) & mask).sum():6d} on the brain")

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 8))
ax0.imshow(sample.std(axis=0), cmap="gray")
ax0.contour(mask, [0.5], colors="y", linewidths=1)
ax0.contour(frame, np.arange(-0.5, len(AREAS)), colors="r", linewidths=0.6)
ax0.set_title("Video std over time, brain outline (yellow), areas (red)")
ax1.imshow(np.ma.masked_less(frame, 0), cmap="tab20", vmin=0, vmax=19, interpolation="nearest")
ax1.contour(mask, [0.5], colors="k", linewidths=1)
for k, a in enumerate(AREAS):
    if (frame == k).any():
        y, x = ndimage.center_of_mass(frame == k)
        ax1.text(x, y, str(k), ha="center", va="center", fontsize=9, weight="bold")
ax1.set_title("Areas in the video frame")
ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=plt.cm.tab20(k)) for k in range(len(AREAS))],
           labels=[f"{k} {a}" for k, a in enumerate(AREAS)], fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
fig.savefig("results/brain_areas.png", dpi=110, bbox_inches="tight")
print("Wrote Data/brain_areas.txt and results/brain_areas.png")
