# AI-Based Smart Waste Segregation System (Raspberry Pi)

A real-time prototype that classifies a single waste item placed in front of a camera as **plastic, paper, metal or organic**, shows the class and confidence on a dashboard with voice feedback, and uses a servo motor to drop the item into the matching bin. Items the model is unsure about go to a fifth **manual-check** bin, and the images are saved so they can be verified and used to retrain the model.

> Course project, IIT Bhilai. Team of four: B24DS009, B24DS011, B24DS019, B24DS020.

## Pipeline

```
Camera capture -> Preprocess (224x224) -> MobileNetV2 (TFLite) -> Class + confidence
      -> confidence >= 0.85 ?  yes -> Servo drops item in the matching bin
                               no  -> "manual check" bin + image saved for verification
      -> Dashboard + voice feedback  ->  verified images feed back into retraining
```

## Team and contributions

| Member | Role | Main contributions |
|---|---|---|
| **Member 1: Joshitha Bangaru (B24DS009)** | **AI/ML model development** | Dataset preparation, image preprocessing, data augmentation, class weighting, MobileNetV2 transfer-learning model, model evaluation, retraining with verified feedback data |
| Member 2: Veda Aishwarya (B24DS019) | Computer vision and data collection | Camera integration, real-time capture, TFLite deployment and prediction, confidence threshold, saving uncertain images |
| Member 3: Nandyala Vaishnavi (B24DS020) | Hardware and physical sorting | Servo integration, five-bin layout, class-to-angle mapping, calibration, hardware testing |
| Member 4: Devi Chandrika (B24DS011) | Software and system integration | Dashboard, manual-check interface, voice feedback, software-hardware communication, end-to-end testing |

All members contributed to testing and system integration.

## System components

### 1. AI/ML model: **Member 1 (Joshitha Bangaru)**
The classifier makes every sorting decision, so it is the core of the system.
- **Data preparation** (`Preprocess_augment_.ipynb`): removed corrupt, tiny and near-duplicate images, fixed rotation, converted to RGB, resized to 224x224 and split 70/15/15 per class and photo style.
- **Augmentation and class weights:** flip, rotation, brightness, contrast, blur and noise on training data only, plus class weights to handle imbalanced classes.
- **Model:** MobileNetV2 transfer learning, exported to TensorFlow Lite (`waste_model.tflite`) for the Raspberry Pi. Output order: `metal, organic, paper, plastic` (`labels.txt`).
- **Retraining:** verified images from the manual-check bin are used to fine-tune the model (`verified_dataset.zip`).

### 2. Camera input and prediction: Member 2 (Veda Aishwarya)
- Collected images and integrated the camera for real-time capture.
- Runs the TFLite model on each frame (`vision.py`, `classifier.py`) and applies the **0.85 confidence threshold**.
- Detects low-confidence predictions and saves those images for manual verification.

### 3. Hardware and physical sorting: Member 3 (Nandyala Vaishnavi)
- Servo motor integration and the five-bin layout (plastic, paper, metal, organic, manual check).
- Class-to-servo-angle mapping and calibration (`servo_control.py`, `gpio_setup.py`, `calibrate_servo.sh`).
- Hardware testing and troubleshooting (`hardware_test.py`).

### 4. Dashboard and system integration: Member 4 (Devi Chandrika)
- Flask dashboard and manual-check page for verifying uncertain items.
- Voice feedback and database logging.
- Connected predictions to the servo and ran end-to-end testing (`main.py`, `dashboard/`).

## Repository contents

| File | Description |
|---|---|
| `Preprocess_augment_.ipynb` | Dataset cleaning, split, class weights and augmentation (Member 1) |
| `Project_Smart_Waste_Detection.zip` | Raspberry Pi application: model, vision, servo control, dashboard, main program |
| `verified_dataset.zip` | Manually verified images from the manual-check workflow |
| `Project_Proposal_Report.pdf` | Project proposal (problem, method, team roles) |
| `AI Smart Waste Segregation System using Raspberry pie.pptx` | Project presentation |

Inside `Project_Smart_Waste_Detection.zip`:

| File / folder | Description |
|---|---|
| `waste_model.tflite`, `labels.txt` | Trained classifier and its class labels |
| `vision.py`, `classifier.py`, `webcam_detection.py` | Camera input and TFLite prediction with the confidence threshold |
| `servo_control.py`, `gpio_setup.py`, `calibrate_servo.sh`, `hardware_test.py` | Servo and bin control, calibration and tests |
| `dashboard/` | Flask dashboard, manual-check page, voice feedback, database, controller |
| `main.py`, `run_demo.sh`, `setup_pi.sh` | Entry point and helper scripts |

## How to run

**1. Prepare the data (Google Colab)**
1. Zip your dataset folder so it contains `raw/<plastic|paper|organic|metal>/<default|real_world>/*.jpg`.
2. Open `Preprocess_augment_.ipynb` in Colab, upload the zip (or mount Google Drive) and run all cells.
3. Download `preprocessed.zip` (train, val, test, train_aug, class weights) and use it for training.

**2. Run the system**
```bash
unzip Project_Smart_Waste_Detection.zip
cd Project
pip install -r requirements.txt                 # numpy<2, tflite-runtime, flask, gpiozero, opencv-python-headless
pip install -r dashboard/requirements.txt       # flask, pillow, pyttsx3, pytest
```

| Mode | Command | What it does |
|---|---|---|
| Test without hardware | `python main.py --demo` | Everything simulated (no camera, model or servo) |
| Real camera, fake servo | `python main.py --mock` | Real camera and model, simulated servo |
| Full system (Raspberry Pi) | `python main.py` or `bash run_demo.sh` | Camera, model, servo and dashboard |

Open the dashboard at `http://<pi-address>:5000`. In the camera window press **SPACE** to classify an item and **Q** to quit. On a Raspberry Pi, voice output also needs `sudo apt install espeak`.

## Tech stack
Python · TensorFlow / Keras · MobileNetV2 · TensorFlow Lite · OpenCV · NumPy · Pillow · Matplotlib · Flask · pyttsx3 · gpiozero · Raspberry Pi · Google Colab

## Future work
Glass, hazardous and special-care waste; larger and more varied datasets; multi-item detection.

## References
1. A. G. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," arXiv:1704.04861, 2017.
2. M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," CVPR, 2018.
