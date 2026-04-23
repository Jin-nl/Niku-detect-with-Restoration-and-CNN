# Niku Detect with Restoration and CNN

TH: โปรเจกต์นี้ใช้โมเดล 2 ขั้นตอนเพื่อวิเคราะห์ระดับความสุกของเนื้อย่างจากภาพที่มี noise หรือภาพคุณภาพไม่ดี โดยเริ่มจากโมเดล U-Net สำหรับกู้คืนภาพ แล้วจึงส่งต่อเข้า CNN เพื่อจำแนกคลาสเป็น `undercooked`, `well_cooked` หรือ `overcooked`

EN: This project uses a two-stage pipeline to analyze grilled meat doneness from noisy or low-quality images. A U-Net restoration model first cleans the image, then a CNN classifier predicts one of three classes: `undercooked`, `well_cooked`, or `overcooked`.

## Features / ความสามารถ

- TH: กู้คืนภาพด้วย U-Net ก่อนทำ classification
- EN: Restores noisy images with U-Net before classification
- TH: จำแนกความสุกของเนื้อ 3 คลาส
- EN: Classifies meat doneness into 3 classes
- TH: รันทดสอบทั้งโฟลเดอร์และบันทึกผลลัพธ์เป็นไฟล์
- EN: Runs folder-level inference and exports prediction files
- TH: รองรับการอัปโหลดรูปเดี่ยวผ่าน command line และ GUI
- EN: Supports single-image upload through both CLI and GUI
- TH: แสดงผลแบบ YOLO-like ด้วยกรอบตรวจจับ ชื่อคลาส และค่า confidence
- EN: Produces a YOLO-like preview with a detection box, class label, and confidence score
- TH: มีสคริปต์วิเคราะห์ผลลัพธ์พร้อม confusion matrix และ metrics
- EN: Includes evaluation scripts for metrics and a confusion matrix

## Project Structure / โครงสร้างโปรเจกต์

```text
.
|-- cnn_tester.py
|-- upload_image_gui.py
|-- niku_analyzer.py
|-- models/
|   |-- cnn_classifier.py
|   |-- restoration_model.py
|   `-- *.pth
|-- notebooks/
|   |-- cnn_classifier.ipynb
|   `-- restoration_model.ipynb
|-- results/
|   |-- confusion_matrix.png
|   |-- metrics.txt
|   `-- other generated outputs
`-- dataset/
```

- TH: `models/restoration_model.py` ใช้สำหรับ train โมเดลกู้คืนภาพ
- EN: `models/restoration_model.py` trains the restoration model
- TH: `models/cnn_classifier.py` ใช้สำหรับ train โมเดลจำแนกคลาส
- EN: `models/cnn_classifier.py` trains the image classifier
- TH: `cnn_tester.py` ใช้สำหรับ inference ทั้งโฟลเดอร์หรือภาพเดี่ยว
- EN: `cnn_tester.py` runs batch or single-image inference
- TH: `upload_image_gui.py` เป็นหน้าต่างสำหรับเลือกรูปและแสดงผลการตรวจจับ
- EN: `upload_image_gui.py` provides a simple uploader window and detection preview
- TH: `niku_analyzer.py` คำนวณ precision, recall, F1-score และ confusion matrix
- EN: `niku_analyzer.py` computes precision, recall, F1-score, and a confusion matrix

## Dataset Layout / โครงสร้างข้อมูล

```text
dataset/
  niku_edr/
    niku_in/     # noisy restoration inputs
    niku_out/    # clean restoration targets
  niku_exre/
    overcooked/
    undercooked/
    well_cooked/
  niku_tsfn/
    overcooked/
    undercooked/
    well_cooked/
```

- TH: `dataset/niku_edr` ใช้สำหรับฝึก restoration model จากคู่ภาพ noisy/clean
- EN: `dataset/niku_edr` is used to train the restoration model with noisy/clean pairs
- TH: `dataset/niku_exre` ใช้สำหรับฝึก classifier
- EN: `dataset/niku_exre` is used to train the classifier
- TH: `dataset/niku_tsfn` ใช้สำหรับทดสอบโมเดล
- EN: `dataset/niku_tsfn` is used for evaluation and inference

Current local dataset counts / จำนวนข้อมูลในเครื่องปัจจุบัน:

- `dataset/niku_edr`: 15,000 noisy images and 15,000 clean target images
- `dataset/niku_exre`: 1,500 classifier training images, 500 per class
- `dataset/niku_tsfn`: 1,800 noisy test images, 600 per class

## Environment Setup / การติดตั้ง

TH: ใช้ Python 3.10 ขึ้นไป แล้วติดตั้งแพ็กเกจที่จำเป็นด้วยคำสั่งด้านล่าง

EN: Use Python 3.10+ and install the required packages with the command below.

```bash
pip install -r requirements.txt
```

Main dependencies / ไลบรารีหลัก:

- `torch`
- `torchvision`
- `Pillow`
- `numpy`
- `matplotlib`
- `scikit-learn`

## Training / การฝึกโมเดล

TH: ฝึกโมเดลกู้คืนภาพ

EN: Train the restoration model.

```bash
python models/restoration_model.py
```

TH: ฝึกโมเดลจำแนกคลาส

EN: Train the classifier.

```bash
python models/cnn_classifier.py --architecture resnet18
```

Useful optional arguments / พารามิเตอร์เพิ่มเติมที่ใช้บ่อย:

- `--epochs`
- `--batch-size`
- `--lr`
- `--image-size`
- `--num-workers`
- `--no-pretrained`

Model checkpoints / ไฟล์โมเดลที่ได้:

- `models/restoration_model.pth`
- `models/cnn_classifier.pth`

## Inference / การทำนายผล

TH: รัน pipeline แบบทั้งโฟลเดอร์เพื่อกู้คืนภาพและจำแนกผลทั้งหมด

EN: Run the full restoration + classification pipeline on the test folder.

```bash
python cnn_tester.py
```

TH: รันกับภาพเดี่ยวจาก command line

EN: Run single-image inference from the command line.

```bash
python cnn_tester.py --image-path path/to/your_image.jpg
```

TH: เปิดหน้าต่างอัปโหลดรูปแบบ GUI

EN: Open the GUI uploader window.

```bash
python upload_image_gui.py
```

Single-image outputs / ผลลัพธ์เมื่อใช้ภาพเดี่ยว:

- `results/single_image_restored.png`
- `results/single_image_detected.png`

GUI outputs / ผลลัพธ์จาก GUI:

- `results/gui_restored_upload.png`
- `results/gui_detected_upload.png`

Batch outputs / ผลลัพธ์จากการรันทั้งโฟลเดอร์:

- `results/predictions.csv`
- `results/cnn_tester_control.niku`
- `results/cnn_tester_results.niku`

TH: โหมดภาพเดี่ยวจะสร้างภาพผลลัพธ์แบบ YOLO-like โดยมีกรอบตรวจจับครอบชิ้นเนื้อหลัก พร้อมชื่อคลาสและ confidence

EN: Single-image mode generates a YOLO-like preview with a bounding box around the main meat region, plus the predicted class and confidence score.

## Evaluation / การประเมินผล

TH: ใช้สคริปต์นี้เพื่อคำนวณ metrics และสร้าง confusion matrix จากผลลัพธ์ที่ได้จาก `cnn_tester.py`

EN: Use this script to compute metrics and generate a confusion matrix from `cnn_tester.py` outputs.

```bash
python niku_analyzer.py
```

Generated evaluation files / ไฟล์ที่สร้าง:

- `results/metrics.txt`
- `results/confusion_matrix.png`

## Result Snapshot / สรุปผลลัพธ์ปัจจุบัน

TH: จากไฟล์ `results/metrics.txt` ที่บันทึกอยู่ในโปรเจกต์นี้

EN: Based on the saved `results/metrics.txt` in this repository.

| Class | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| overcooked | 0.9019 | 0.8583 | 0.8796 |
| undercooked | 0.9696 | 0.9583 | 0.9640 |
| well_cooked | 0.8333 | 0.8833 | 0.8576 |

Average F1-score / ค่าเฉลี่ย F1-score: `0.9004`

## Notes / หมายเหตุ

- TH: ระบบจะใช้ CUDA อัตโนมัติถ้ามี GPU ไม่เช่นนั้นจะ fallback ไปใช้ CPU
- EN: The code uses CUDA automatically when available; otherwise it falls back to CPU
- TH: `cnn_tester.py` เปิดใช้ horizontal-flip test-time augmentation เป็นค่าเริ่มต้น และปิดได้ด้วย `--disable-tta`
- EN: `cnn_tester.py` enables horizontal-flip test-time augmentation by default; disable it with `--disable-tta`
- TH: dataset และไฟล์ checkpoint ขนาดใหญ่ไม่ได้ถูก track ไว้ใน git
- EN: Large datasets and checkpoint files are intentionally excluded from git tracking
