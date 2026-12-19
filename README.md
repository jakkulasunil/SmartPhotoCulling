<<<<<<< HEAD
# Smart Photo Culling

A reusable Windows desktop application for screening JPEG photography projects.

## What it does
- Scans `.jpg` and `.jpeg` files recursively, including subfolders.
- Groups visually similar images using perceptual hashing.
- Measures overall image sharpness and exposure.
- Optional face/eye analysis using MediaPipe Face Mesh:
  - Detects faces and estimates whether eyes may be open, closed, or need review.
  - Measures sharpness in face and eye regions.
- Ranks images and copies shortlisted/review images into an output folder.
- Creates CSV and (if pandas/openpyxl are installed) Excel reports.

## Important limitations
This is an assisted culling tool, not a substitute for a photographer's final review.
- Eye-open detection is a heuristic based on facial landmarks. Glasses, head turns, motion, facial expression, low light, and occlusion can cause false results.
- Blur scores are heuristics and depend on image size, subject detail, noise, and depth of field. Calibrate decisions by reviewing sample results.
- Similarity grouping is visual/perceptual, not semantic. It may group near-identical frames and may miss images with major crops or lighting changes.
- The app does not judge artistic value, composition, emotion, or client preferences reliably.
- It never deletes or edits source files. It copies files into output folders.

## Requirements
Recommended: Windows 10/11, Python 3.10 or 3.11 (64-bit).

Install Python from python.org and ensure "Add Python to PATH" is checked.

## Install
Open Command Prompt in this folder and run:

```bash
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

If MediaPipe installation fails on your Python version, use Python 3.10 or 3.11 64-bit and retry. Face/eye analysis is optional; without MediaPipe, blur, exposure, and similar-image screening still work.

## Run
```bash
py smart_photo_culling.py
```

1. Choose the folder containing JPEG photographs.
2. Choose an output folder (the default is a new folder inside the source folder).
3. Keep "Analyze faces and eyes" checked if MediaPipe is installed.
4. Click **Analyze photographs**.
5. Review the generated folders and report before sharing with the client.

## Output structure
```text
SmartPhotoCulling_Output/
  01_Best_Photos/
  02_Good_Photos/
  03_Closed_Eyes_Review/
  04_Face_Blur_Review/
  05_Image_Blur_Review/
  06_Similar_Groups/
  07_Manual_Review/
  Photo_Quality_Report.csv
  Photo_Quality_Report.xlsx
```

A photograph may appear in more than one review folder because the folders represent separate reasons to inspect it.

## Practical workflow
Start with a small test folder of 100–200 photos. Check the results, especially closed-eye and blur flags, before processing a full wedding or event. Do not send `01_Best_Photos` to a client without a final visual check.
=======
# SmartPhotoCulling
>>>>>>> 2e22e03772f2db74a13e317c9b19e221e182d042
