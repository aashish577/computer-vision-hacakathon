# Height Estimator — iPhone 13 reference calibration

## Why the iPhone reference helps
A monocular webcam can’t infer real-world scale by itself. Using your iPhone 13 (known height **5.78 in = 14.67 cm**)
gives a true meters-per-pixel scale, improving accuracy.

## Install (recommended)
Use Python 3.12 in a clean environment.

### Conda
```bash
conda create -n heightmp python=3.12 -y
conda activate heightmp
pip install -r requirements.txt
```

## Run
```bash
python height_estimator.py
```

## Calibration steps (important)
1) Stand so your **full body** is visible in the camera (head + feet).
2) Hold your iPhone **vertical** and **flat against your torso** (same distance as your body).
3) Press **c**. The frame freezes.
4) Click the **TOP** of the phone, then the **BOTTOM**.
5) You return to live mode; it will show **Scale: PHONE reference**.

If you move closer/farther from the camera, press **c** again.

## Controls
- c = calibrate with phone
- r = reset calibration (fallback to shoulder prior)
- q = quit
