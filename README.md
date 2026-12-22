# Human activity classification: Standing vs Walking

## Method
1. YOLOv8n finds each person.
2. YOLOv8n-cls, pretrained on ImageNet and fine-tuned here, classifies the crop.
3. In video, track predictions are smoothed and person displacement is used as
   an additional walking cue when a single frame is ambiguous.

## Dataset
100 standing and 100 walking images from
github.com/AryaSree-git/Standing-walking-classifier, whose README credits
"Human Activity Detection" on Roboflow Universe (CC BY 4.0). The crops in data/
are cut from those images. One walking image had no detected person (99 used).

## Results
Cross-validation holding out whole people (grouped by eye into 5 groups):

**184 of 199 correct (92.5%)**

| true \ predicted | standing | walking |
|---|---|---|
| standing | 97 | 3 |
| walking | 12 | 87 |

One group has standing images only. model.pt is then trained on all 199 crops,
so the figure estimates the method, not that exact file.

## Limitations
- All images come from one corridor. Standing people mostly face the camera and
  walking people are seen side-on, so the model can use view direction as a
  shortcut. The 92.5% does not show how it does elsewhere.
- A single frame carries no motion.
- The motion cue assumes a mostly fixed camera; camera movement can look like
  person movement.

To improve: add walking seen from front and back, standing seen from the side,
and more places. A temporal model over pose keypoints is a further step.

## Run the project (Windows PowerShell)

Open PowerShell in the project folder, then create and activate a virtual
environment and install the dependencies:

```powershell
cd D:\activity\activity
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run inference on a video using the included `model.pt`. Replace the example
source path with the path to your video:

```powershell
New-Item -ItemType Directory -Force output
python infer_video.py --source "D:\path\to\your_video.mp4" --output "output\predictions.mp4"
```

For the three videos in `D:\activity\files (2)`, run:

```powershell
python infer_video.py --source "D:\activity\files (2)\1_person_standing_indoor.mp4" --output "output\1_person_standing_indoor_predictions.mp4"
python infer_video.py --source "D:\activity\files (2)\2_people_walking_outdoor.mp4" --output "output\2_people_walking_outdoor_predictions.mp4"
python infer_video.py --source "D:\activity\files (2)\3_worker_walking_away.mp4" --output "output\3_worker_walking_away_predictions.mp4"
```

The annotated videos are saved in `output\`. For webcam inference, use
`python infer_video.py --source 0 --output output\webcam_predictions.mp4 --show`.
YOLO weights download automatically the first time they are needed.

To retrain the model on the included dataset and overwrite `model.pt`:

```powershell
python train.py
```

Run the focused motion tests with:

```powershell
python -m unittest discover -s tests -v
```

To rebuild data/ from the public source: delete data/, then run get_data.py.

To use your own footage: put files in raw/standing/ and raw/walking/, move data/
aside, run prepare_data.py, check the crops, then run train.py. It holds out whole
source files. If one person appears in several files, give those crops the same
name prefix before the "__", or the score will be inflated.

Ultralytics YOLO is licensed AGPL-3.0.
