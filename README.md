# Bangla number plate recognition

Finds number plates in a camera picture and reads them, including Bangla district names, class letters, digits and hand-painted plates. It can open a gate for listed vehicles and keep a log in Excel or Google Sheets.

**[Try it in your browser](https://nirobelias.github.io/eliashossen/lab.html#plates)**

![A campus gate with a camera watching the lane](docs/cover.jpg)
<sub>Illustration made with Gemini. Not a real photograph.</sub>

This is a new, open implementation of the method in:

> Md. Maruf Prodhan, Md. Elias Hossen, Jannatul Tasnim, Shuvendhu Malakar, Md. Rokunuzzaman. *Automatic Real Time Vehicle (Any Type of) Number Plate Recognition.* 8th International Conference on Mechanical Engineering and Renewable Energy (ICMERE 2025), Chattogram, Bangladesh. [Paper](https://www.researchgate.net/publication/397884848_AUTOMATIC_REAL_TIME_VEHICLE_ANY_TYPE_OF_NUMBER_PLATE_RECOGNITION)

It is not the code or the trained models from the paper. The paper's ~10,000 photos are not public, so these models were trained only on generated images. **Expect mistakes on real photographs until you retrain with your own (see below).**

![Generated street scenes with plates found and read](docs/examples.jpg)

## How it follows the paper

| In the paper | Here |
|---|---|
| Background from the median of ≥50 frames, one kept every 20, rebuilt every 10 minutes | [`anpr/motion.py`](anpr/motion.py), same settings |
| Moving objects under 4,500 pixels are dropped | The same |
| YOLOv5 finds the plate (1 class, `np.onnx`) | A small YOLO-style detector written from scratch, exported to ONNX |
| YOLOv5 reads it (105 classes, `vh.onnx`) | The same network shape with 105 classes: 10 digits, 30 class letters, "metro" and the 64 districts ([`anpr/charset.py`](anpr/charset.py)). The paper does not list its classes, so this set is a reconstruction |
| Gate opens for known vehicles, others flagged | [`anpr/gate.py`](anpr/gate.py). Incomplete readings go to a person, never through the gate |
| Excel log and Google Sheets with a service account | The same |

Everything runs on a CPU with ONNX Runtime. PyTorch is only needed to train.

## Results on generated images

Measured on images not used in training (`python evaluate.py`, all numbers in [`docs/results.json`](docs/results.json)):

| | |
|---|---|
| Plates found | 87% of 839, with 99% of detections correct |
| Whole plate read correctly, printed fonts used in training | 99% |
| ...printed, a font never seen in training | 62% |
| ...hand-painted style, fonts used in training | 83% |
| ...hand-painted style, a font never seen | 71% |
| Single characters read correctly, unseen fonts | 95% |
| Scene in, correct text out (plates at least 90 px wide) | 72% |
| Time per image on one CPU core | about 6 ms to find, 4 ms to read |

The drop on unseen fonts is the honest picture: the reader learned these fonts, not Bangla handwriting in general. Real plates and real handwriting will be harder still.

## Run it

```
pip install -r requirements.txt
python -m pytest
python watch.py photo.jpg
python watch.py gate.mp4 --allowed allowed.csv --log plates.xlsx
python watch.py rtsp://user:password@camera/stream --allowed allowed.csv
```

`allowed.csv` needs a `plate` column. Bangla or 0-9 digits both work, for example `ঢাকা মেট্রো-গ 12-3456`.

To log to Google Sheets as well (section 4.2 of the paper): `pip install gspread`, make a service account, share the sheet with its email, then add `--google-key key.json --google-sheet "Number plates"`.

## Train on your own photos

```
pip install torch onnx
python train.py plate --data my_plates          # whole pictures, one box per plate
python train.py reader --data my_characters     # plate crops, one box per character class
python train.py reader --handwriting my_letters # folders of real handwritten characters
```

`--data` takes YOLO format: `images/*.jpg` and `labels/*.txt` with `class cx cy w h`. Real images are mixed half and half with generated ones. For the reader, class numbers follow `anpr/charset.py`. `--handwriting` takes one folder per class, named with the Bangla text of the class, for example from the Ekush or BanglaLekha datasets.

## Licence

Code: MIT. Fonts in `assets/fonts`: SIL Open Font License, see the files there.
