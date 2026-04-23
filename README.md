# Niku Detect with Restoration and CNN

## ภาษาไทย

โปรเจกต์นี้ใช้โมเดล 2 ขั้นตอนเพื่อวิเคราะห์ระดับความสุกของเนื้อย่างจากภาพที่มี noise หรือภาพคุณภาพไม่ดี โดยเริ่มจากโมเดล U-Net สำหรับกู้คืนภาพ แล้วจึงส่งต่อเข้า CNN เพื่อจำแนกคลาสเป็น `undercooked`, `well_cooked` และ `overcooked`

### ความสามารถ

- กู้คืนภาพด้วย U-Net ก่อนทำ classification
- จำแนกระดับความสุกของเนื้อ 3 คลาส
- รันทดสอบทั้งโฟลเดอร์และบันทึกผลลัพธ์เป็นไฟล์
- รองรับการอัปโหลดรูปเดี่ยวผ่าน command line และ GUI
- แสดงผลแบบ YOLO-like ด้วยกรอบตรวจจับ ชื่อคลาส และค่า confidence
- มีสคริปต์วิเคราะห์ผลลัพธ์พร้อม metrics และ confusion matrix

### โครงสร้างโปรเจกต์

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

- `models/restoration_model.py` ใช้สำหรับ train โมเดลกู้คืนภาพ
- `models/cnn_classifier.py` ใช้สำหรับ train โมเดลจำแนกคลาส
- `cnn_tester.py` ใช้สำหรับ inference ทั้งโฟลเดอร์หรือภาพเดี่ยว
- `upload_image_gui.py` เป็นหน้าต่างสำหรับเลือกรูปและแสดงผลการตรวจจับ
- `niku_analyzer.py` ใช้คำนวณ precision, recall, F1-score และ confusion matrix

### โครงสร้างข้อมูล

```text
dataset/
  niku_edr/
    niku_in/     # ภาพ noisy สำหรับ restoration
    niku_out/    # ภาพ clean target
  niku_exre/
    overcooked/
    undercooked/
    well_cooked/
  niku_tsfn/
    overcooked/
    undercooked/
    well_cooked/
```

- `dataset/niku_edr` ใช้สำหรับฝึก restoration model จากคู่ภาพ noisy/clean
- `dataset/niku_exre` ใช้สำหรับฝึก classifier
- `dataset/niku_tsfn` ใช้สำหรับทดสอบและ inference

จำนวนข้อมูลในเครื่องปัจจุบัน:

- `dataset/niku_edr`: 15,000 noisy images และ 15,000 clean target images
- `dataset/niku_exre`: 1,500 ภาพสำหรับฝึก classifier แบ่งคลาสละ 500 ภาพ
- `dataset/niku_tsfn`: 1,800 noisy test images แบ่งคลาสละ 600 ภาพ

### การติดตั้ง

ใช้ Python 3.10 ขึ้นไป แล้วติดตั้งแพ็กเกจที่จำเป็นด้วยคำสั่ง:

```bash
pip install -r requirements.txt
```

ไลบรารีหลัก:

- `torch`
- `torchvision`
- `Pillow`
- `numpy`
- `matplotlib`
- `scikit-learn`

### การฝึกโมเดล

ฝึกโมเดลกู้คืนภาพ:

```bash
python models/restoration_model.py
```

ฝึกโมเดลจำแนกคลาส:

```bash
python models/cnn_classifier.py --architecture resnet18
```

พารามิเตอร์ที่ใช้บ่อย:

- `--epochs`
- `--batch-size`
- `--lr`
- `--image-size`
- `--num-workers`
- `--no-pretrained`

ไฟล์โมเดลที่ได้:

- `models/restoration_model.pth`
- `models/cnn_classifier.pth`

### การทำนายผล

รัน pipeline แบบทั้งโฟลเดอร์:

```bash
python cnn_tester.py
```

รันกับภาพเดี่ยวจาก command line:

```bash
python cnn_tester.py --image-path path/to/your_image.jpg
```

เปิดหน้าต่างอัปโหลดรูปแบบ GUI:

```bash
python upload_image_gui.py
```

ผลลัพธ์เมื่อใช้ภาพเดี่ยว:

- `results/single_image_restored.png`
- `results/single_image_detected.png`

ผลลัพธ์จาก GUI:

- `results/gui_restored_upload.png`
- `results/gui_detected_upload.png`

ผลลัพธ์จากการรันทั้งโฟลเดอร์:

- `results/predictions.csv`
- `results/cnn_tester_control.niku`
- `results/cnn_tester_results.niku`

โหมดภาพเดี่ยวจะสร้างภาพผลลัพธ์แบบ YOLO-like โดยมีกรอบตรวจจับครอบชิ้นเนื้อหลัก พร้อมชื่อคลาสและ confidence

### การประเมินผล

ใช้สคริปต์นี้เพื่อคำนวณ metrics และสร้าง confusion matrix:

```bash
python niku_analyzer.py
```

ไฟล์ที่สร้าง:

- `results/metrics.txt`
- `results/confusion_matrix.png`

### สรุปผลลัพธ์ปัจจุบัน

จากไฟล์ `results/metrics.txt` ที่บันทึกอยู่ในโปรเจกต์นี้:

| Class | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| overcooked | 0.9019 | 0.8583 | 0.8796 |
| undercooked | 0.9696 | 0.9583 | 0.9640 |
| well_cooked | 0.8333 | 0.8833 | 0.8576 |

ค่าเฉลี่ย F1-score: `0.9004`

### หมายเหตุ

- ระบบจะใช้ CUDA อัตโนมัติถ้ามี GPU ไม่เช่นนั้นจะ fallback ไปใช้ CPU
- `cnn_tester.py` เปิดใช้ horizontal-flip test-time augmentation เป็นค่าเริ่มต้น และปิดได้ด้วย `--disable-tta`
- dataset และไฟล์ checkpoint ขนาดใหญ่ไม่ได้ถูก track ไว้ใน git

---

## English

This project uses a two-stage pipeline to analyze grilled meat doneness from noisy or low-quality images. A U-Net restoration model first cleans the image, then a CNN classifier predicts one of three classes: `undercooked`, `well_cooked`, and `overcooked`.

### Features

- Restores noisy images with U-Net before classification
- Classifies meat doneness into 3 classes
- Runs folder-level inference and exports prediction files
- Supports single-image upload through both CLI and GUI
- Produces a YOLO-like preview with a detection box, class label, and confidence score
- Includes evaluation scripts for metrics and a confusion matrix

### Project Structure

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

- `models/restoration_model.py` trains the restoration model
- `models/cnn_classifier.py` trains the classifier
- `cnn_tester.py` runs folder-level or single-image inference
- `upload_image_gui.py` provides a simple uploader window and detection preview
- `niku_analyzer.py` computes precision, recall, F1-score, and a confusion matrix

### Dataset Layout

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

- `dataset/niku_edr` is used to train the restoration model with noisy/clean pairs
- `dataset/niku_exre` is used to train the classifier
- `dataset/niku_tsfn` is used for evaluation and inference

Current local dataset counts:

- `dataset/niku_edr`: 15,000 noisy images and 15,000 clean target images
- `dataset/niku_exre`: 1,500 classifier training images, 500 per class
- `dataset/niku_tsfn`: 1,800 noisy test images, 600 per class

### Environment Setup

Use Python 3.10+ and install the required packages with:

```bash
pip install -r requirements.txt
```

Main dependencies:

- `torch`
- `torchvision`
- `Pillow`
- `numpy`
- `matplotlib`
- `scikit-learn`

### Training

Train the restoration model:

```bash
python models/restoration_model.py
```

Train the classifier:

```bash
python models/cnn_classifier.py --architecture resnet18
```

Useful optional arguments:

- `--epochs`
- `--batch-size`
- `--lr`
- `--image-size`
- `--num-workers`
- `--no-pretrained`

Generated checkpoints:

- `models/restoration_model.pth`
- `models/cnn_classifier.pth`

### Inference

Run the full restoration + classification pipeline:

```bash
python cnn_tester.py
```

Run single-image inference from the command line:

```bash
python cnn_tester.py --image-path path/to/your_image.jpg
```

Open the GUI uploader window:

```bash
python upload_image_gui.py
```

Single-image outputs:

- `results/single_image_restored.png`
- `results/single_image_detected.png`

GUI outputs:

- `results/gui_restored_upload.png`
- `results/gui_detected_upload.png`

Batch outputs:

- `results/predictions.csv`
- `results/cnn_tester_control.niku`
- `results/cnn_tester_results.niku`

Single-image mode generates a YOLO-like preview with a bounding box around the main meat region, plus the predicted class and confidence score.

### Evaluation

Use this script to compute metrics and generate a confusion matrix:

```bash
python niku_analyzer.py
```

Generated evaluation files:

- `results/metrics.txt`
- `results/confusion_matrix.png`

### Current Result Snapshot

Based on the saved `results/metrics.txt` in this repository:

| Class | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| overcooked | 0.9019 | 0.8583 | 0.8796 |
| undercooked | 0.9696 | 0.9583 | 0.9640 |
| well_cooked | 0.8333 | 0.8833 | 0.8576 |

Average F1-score: `0.9004`

### Notes

- The code uses CUDA automatically when available; otherwise it falls back to CPU
- `cnn_tester.py` enables horizontal-flip test-time augmentation by default; disable it with `--disable-tta`
- Large datasets and checkpoint files are intentionally excluded from git tracking
