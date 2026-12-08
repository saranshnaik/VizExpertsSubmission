# CAD vs Real: Part Presence Check

Solution for **Problem Statement 1**: for every part listed in the json, decide whether it is **present** or **absent** in the real photo, and highlight the result on the CAD and real images.

| Path | What it is |
|---|---|
| `solution/part_check.ipynb` | Working code (Google Colab, GPU) |
| `solution/requirements.txt` | Libraries (all preinstalled on Colab) |
| `output/part_check_output.ipynb` | Same notebook with all outputs from a full run |
| `output/result_images/` | Result figures: one per real photo, plus the data overview and synthetic training samples |

The sample data is not included. The notebook reads it from Google Drive.

## Data

The sample files map to the task description like this:

| Task description | File in the data |
|---|---|
| Real image | `BG_00.png`, `BG_00_TestImage*.png` |
| CAD image | `FG_00.png` |
| Mask | `Mask_00_00.bmp` (part id stored in the red channel) |
| Part list | `0000.json` (`StencilValue` = pixel value in the mask) |

There are two cases: the box (`AI_sample_CAD/`, 4 real photos) and the plate side (`AI_sample_CAD/TestCase2/`, 1 real photo). In each case the real photo, CAD image and mask are pixel-aligned.

## Approach

```
CAD image + mask ──► synthetic training crops ──► DINOv2 features ──► small classifier
                                                                          │
Real photo + mask ──► crop per part ──────────► DINOv2 features ──────────┴──► present / absent
```

1. **Locate each part.** The mask gives the pixels of each part. Tiny noise pieces in the mask are removed. Parts with no pixels are reported as *not visible* (hidden in this view), and parts under 1000 px as *too small*.
2. **Make synthetic training data from the CAD image only.** For each part, a square crop is taken and turned into:
   - *present*: the part as it is, sometimes rotated or recoloured
   - *absent*: the part erased (inpainted), replaced by a dark hole, or covered by random marks

   Every crop gets random colour, inversion, greyscale, blur, noise and small shifts, so the model has to ignore the difference between a CAD render and a photo. **No real photo is used for training.**
3. **Features.** A frozen pretrained DINOv2 (base) model turns each crop into features averaged over three regions: inside the part, around the part, and the whole crop.
4. **Classifier.** A small MLP sees the features of the crop, the features of the clean CAD crop, and their product, and predicts present vs absent. 5 classifiers are trained and their scores averaged for stability.
5. **Check and draw.** Each real photo is cropped at the same places and scored.
   - Present parts are outlined in green on the CAD and real images.
   - Absent parts are filled in red on the real image, with labels.
   - A table lists every part with its score and status.

Training and checking all photos takes a few minutes on a Colab GPU.

### Why not a simpler method

These were tried first. Each one failed on at least one sample case:
- pixel and edge comparisons
- direct similarity between CAD and real crops (ResNet, DINOv2)
- CLIP text prompts
- SAM shape matching

The CAD render looks very different from the photo (dark bolts on a blue box vs. silver bolts on a grey box). Removed parts can still leave a similar shape behind: a scribble keeps the hexagon outline, and an empty bolt hole is round and about the same size. Training on synthetic present/absent examples made from the CAD itself handled these cases best.

## How to run

1. In Google Drive, add a shortcut to the `AI_sample_CAD` folder in *My Drive*.
2. Open `solution/part_check.ipynb` in Google Colab and select a GPU runtime.
3. Run all cells and allow Drive access when asked. If the folder is somewhere else, change `DATA_DIR` in the settings cell.

## Results

From the run saved in `output/part_check_output.ipynb` (figures in `output/result_images/`):

| Real photo | What was changed in the photo | Expected absent | Detected absent | Outcome |
|---|---|---|---|---|
| `BG_00.png` | nothing | none | none | correct |
| `BG_00_TestImage.png` | top-right bolt head and washer removed | `large_washer_1`, `…_1.021` | `large_washer_1`, `…_1.021` | correct |
| `BG_00_TestImage2.png` | top-right bolt pasted back rotated | none | `large_washer_1`, `…_1.021` | 2 false alarms |
| `BG_00_TestImage3.png` | top-left bolt head scribbled over | `…_1.017` | `…_1.017`, `large_washer_4` | correct + 1 false alarm |
| `TestCase2/BG_00.png` | top two plate bolts missing | `Bolts_M8_1`, `Bolts_M8_2` | none | 2 missed |

`…_1.021` is short for `hex nut style 1 gradeab_iso-7_BRep_1.021`.

Overall, 64 parts were checked across the 5 photos: 59 correct, 3 false alarms and 2 missed.

What the errors show:
- **Rotated bolt (`TestImage2`)**: the pasted bolt is also smaller and slightly offset. It no longer fills the CAD outline, so the model treats it as missing. Telling "moved or resized" apart from "missing" needs a position and size check, which this solution does not do.
- **Washer under the scribbled head (`TestImage3`)**: the washer is a thin ring around the head. Its crop is dominated by the scribble in the middle.
- **Plate bolts (`TestCase2`)**: the missing bolts scored 0.70, against 1.00 for the bolts that are there, so they ranked lower but stayed above the 0.5 threshold. A real empty hole shows as a dark rim with plate-coloured inside. The synthetic "hole" samples are filled dark discs, so they don't match it well.
- Results change somewhat between training runs. Averaging 5 classifiers reduces this but does not remove it.

## Limitations

- The CAD image, mask and photo must be aligned (true for this data). New photos would need a registration step first.
- Only presence is checked. Wrong position, rotation or size is not reported.
- Hidden parts and very small parts (thread ends, under 1000 px) can't be judged from one view.
- The decision threshold (0.5) was not tuned on real photos. With more real examples it should be calibrated.

## Possible improvements

- Make the synthetic absent samples more realistic: empty holes drawn as a dark rim with surface colour inside, and real thread holes for bolts.
- Compare each part's score with the scores of identical parts in the same photo (e.g. four identical plate bolts). A part scoring far below its twins is likely missing.
- Fine-tune the last DINOv2 blocks on the synthetic data, or add a few labelled real photos.
- Render the CAD from several viewpoints and lighting setups to get more varied training data.
- Use several camera views to cover hidden and small parts.
