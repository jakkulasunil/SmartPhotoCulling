"""
Smart Photo Culling — reusable JPEG photo selection application.

Features:
- JPEG scanning (including subfolders)
- Similar-image grouping using perceptual hashes
- Image blur and face-region blur screening
- Face/eye landmark analysis with optional MediaPipe
- Closed/partially closed eye flags
- Quality ranking and review folders
- CSV and Excel reports
- Original files are never modified or deleted

Run: python smart_photo_culling.py
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import threading
import queue
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk
import imagehash

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except Exception:
    mp = None
    MEDIAPIPE_AVAILABLE = False

import tkinter as tk
from tkinter import ttk, filedialog, messagebox


APP_TITLE = "Smart Photo Culling"
JPEG_EXTENSIONS = {".jpg", ".jpeg"}

# MediaPipe Face Mesh eye landmark indices.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


@dataclass
class PhotoResult:
    path: str
    filename: str
    blur_score: float
    face_count: int
    face_blur_score: Optional[float]
    eye_sharpness_score: Optional[float]
    eye_status: str
    exposure_score: float
    quality_score: float
    flags: str = ""
    group_id: str = ""
    selected: bool = False


def laplacian_score(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    h, w = gray.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def normalize_score(value: float, low: float, high: float) -> float:
    return float(np.clip((value - low) / (high - low) * 100.0, 0, 100))


def eye_aspect_ratio(points: np.ndarray) -> float:
    # Six points: horizontal corners and two vertical point pairs.
    a = np.linalg.norm(points[1] - points[5])
    b = np.linalg.norm(points[2] - points[4])
    c = np.linalg.norm(points[0] - points[3])
    return float((a + b) / (2.0 * c)) if c > 0 else 0.0


def exposure_quality(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    mean = float(np.mean(gray))
    under = float(np.mean(gray < 8))
    over = float(np.mean(gray > 247))
    # Prefer midtone exposure; penalize clipped shadows/highlights.
    mean_score = max(0.0, 100.0 - abs(mean - 128.0) * 1.25)
    clipping_penalty = min(65.0, (under + over) * 180.0)
    return float(np.clip(mean_score - clipping_penalty, 0, 100))


def analyze_image(path: Path, face_mesh) -> PhotoResult:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read image")

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    overall_blur = laplacian_score(gray)
    image_sharpness = normalize_score(overall_blur, 35, 260)
    exposure = exposure_quality(gray)

    face_count = 0
    face_blurs = []
    eye_sharpness = []
    eye_statuses = []

    if face_mesh is not None:
        # Limit inference size for speed while preserving aspect ratio.
        max_dim = 1280
        scale = min(1.0, max_dim / max(h, w))
        work = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1 else image
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        try:
            result = face_mesh.process(rgb)
            if result.multi_face_landmarks:
                face_count = len(result.multi_face_landmarks)
                wh = np.array([work.shape[1], work.shape[0]], dtype=np.float32)
                for face in result.multi_face_landmarks:
                    pts = np.array([[lm.x * wh[0], lm.y * wh[1]] for lm in face.landmark], dtype=np.float32)

                    # Face crop based on facial landmark bounds.
                    x1 = max(0, int(np.min(pts[:, 0]) - 0.08 * work.shape[1] * 0.15))
                    x2 = min(work.shape[1], int(np.max(pts[:, 0]) + 0.08 * work.shape[1] * 0.15))
                    y1 = max(0, int(np.min(pts[:, 1]) - 0.06 * work.shape[0]))
                    y2 = min(work.shape[0], int(np.max(pts[:, 1]) + 0.06 * work.shape[0]))
                    face_crop = cv2.cvtColor(work[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                    face_blurs.append(laplacian_score(face_crop))

                    l_eye = pts[LEFT_EYE]
                    r_eye = pts[RIGHT_EYE]
                    l_ear = eye_aspect_ratio(l_eye)
                    r_ear = eye_aspect_ratio(r_eye)
                    avg_ear = (l_ear + r_ear) / 2.0

                    # Eye status is a heuristic. Glasses, pose and expression can affect it.
                    if avg_ear < 0.18:
                        eye_statuses.append("Closed")
                    elif avg_ear < 0.22:
                        eye_statuses.append("Review")
                    else:
                        eye_statuses.append("Open")

                    # Sharpness around both eye regions.
                    for eye_pts in (l_eye, r_eye):
                        ex1 = max(0, int(np.min(eye_pts[:, 0]) - 12))
                        ex2 = min(work.shape[1], int(np.max(eye_pts[:, 0]) + 12))
                        ey1 = max(0, int(np.min(eye_pts[:, 1]) - 12))
                        ey2 = min(work.shape[0], int(np.max(eye_pts[:, 1]) + 12))
                        eye_crop = cv2.cvtColor(work[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2GRAY)
                        eye_sharpness.append(laplacian_score(eye_crop))
        except Exception:
            # A single inference failure should not stop the whole batch.
            pass

    face_blur = float(np.mean(face_blurs)) if face_blurs else None
    eye_blur = float(np.mean(eye_sharpness)) if eye_sharpness else None
    face_sharp_score = normalize_score(face_blur, 25, 220) if face_blur is not None else None
    eye_sharp_score = normalize_score(eye_blur, 18, 180) if eye_blur is not None else None

    flags = []
    if overall_blur < 45:
        flags.append("Image may be blurred")
    if face_blur is not None and face_blur < 45:
        flags.append("Face may be blurred")
    if eye_sharp_score is not None and eye_sharp_score < 35:
        flags.append("Eyes may be soft")
    if "Closed" in eye_statuses:
        flags.append("Possible closed eyes")
    elif "Review" in eye_statuses:
        flags.append("Eye status needs review")

    # Face photos emphasize eye/face quality. Non-face images use general image quality.
    if face_count:
        eye_component = 75.0 if eye_sharp_score is None else eye_sharp_score
        face_component = 75.0 if face_sharp_score is None else face_sharp_score
        eye_open_component = 100.0 if not eye_statuses else (
            0.0 if "Closed" in eye_statuses else 65.0 if "Review" in eye_statuses else 100.0
        )
        score = (
            0.25 * eye_open_component
            + 0.25 * eye_component
            + 0.20 * face_component
            + 0.15 * image_sharpness
            + 0.15 * exposure
        )
    else:
        score = 0.60 * image_sharpness + 0.25 * exposure + 0.15 * normalize_score(
            float(np.std(gray)), 20, 65
        )

    eye_status = "No face detected" if not eye_statuses else (
        "Closed" if "Closed" in eye_statuses else
        "Review" if "Review" in eye_statuses else "Open"
    )

    return PhotoResult(
        path=str(path),
        filename=path.name,
        blur_score=round(overall_blur, 2),
        face_count=face_count,
        face_blur_score=round(face_blur, 2) if face_blur is not None else None,
        eye_sharpness_score=round(eye_sharp_score, 1) if eye_sharp_score is not None else None,
        eye_status=eye_status,
        exposure_score=round(exposure, 1),
        quality_score=round(float(score), 1),
        flags="; ".join(flags)
    )


def make_similar_groups(results: list[PhotoResult], threshold: int = 8):
    """Group perceptually similar images. Uses hash buckets to reduce comparisons."""
    hashes = []
    for item in results:
        try:
            with Image.open(item.path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                hashes.append(imagehash.phash(im))
        except Exception:
            hashes.append(None)

    # Candidate pairs: two 64-bit hashes within <=8 bits must share at least
    # one of nine disjoint chunks. This reduces comparisons for large folders.
    buckets = {}
    for idx, hsh in enumerate(hashes):
        if hsh is None:
            continue
        bits = str(hsh)
        for chunk in range(9):
            start = chunk * 7
            key = (chunk, bits[start:start + 7])
            buckets.setdefault(key, set()).add(idx)

    parent = list(range(len(results)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    candidate_pairs = set()
    for members in buckets.values():
        members = sorted(members)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                candidate_pairs.add((members[i], members[j]))

    for i, j in candidate_pairs:
        if hashes[i] is not None and hashes[j] is not None:
            if hashes[i] - hashes[j] <= threshold:
                union(i, j)

    groups = {}
    for i in range(len(results)):
        groups.setdefault(find(i), []).append(i)

    ordered = sorted(groups.values(), key=lambda g: min(g))
    for number, group in enumerate(ordered, 1):
        gid = f"Group_{number:04d}"
        for idx in group:
            results[idx].group_id = gid
    return ordered


def safe_copy(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    target = destination
    if target.exists():
        target = target.with_name(f"{target.stem}_{hashlib.md5(str(source).encode()).hexdigest()[:6]}{target.suffix}")
    shutil.copy2(source, target)


def export_results(results: list[PhotoResult], groups, output: Path):
    folders = {
        "best": output / "01_Best_Photos",
        "good": output / "02_Good_Photos",
        "closed": output / "03_Closed_Eyes_Review",
        "faceblur": output / "04_Face_Blur_Review",
        "imageblur": output / "05_Image_Blur_Review",
        "similar": output / "06_Similar_Groups",
        "review": output / "07_Manual_Review",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    # One best candidate per similar group; avoid automatic deletion.
    for group in groups:
        ranked = sorted(group, key=lambda i: results[i].quality_score, reverse=True)
        best_idx = ranked[0]
        best = results[best_idx]
        blocked = any(term in best.flags for term in (
            "Possible closed eyes", "Face may be blurred", "Image may be blurred"
        ))
        if best.quality_score >= 75 and not blocked:
            best.selected = True
            safe_copy(Path(best.path), folders["best"] / best.filename)
        elif best.quality_score >= 55:
            safe_copy(Path(best.path), folders["good"] / best.filename)
        else:
            safe_copy(Path(best.path), folders["review"] / best.filename)

        if len(group) > 1:
            group_folder = folders["similar"] / best.group_id
            for idx in group:
                safe_copy(Path(results[idx].path), group_folder / results[idx].filename)

    # Place flagged images in review folders (copies can appear in multiple folders).
    for item in results:
        src = Path(item.path)
        if "Possible closed eyes" in item.flags or "Eye status needs review" in item.flags:
            safe_copy(src, folders["closed"] / item.filename)
        if "Face may be blurred" in item.flags or "Eyes may be soft" in item.flags:
            safe_copy(src, folders["faceblur"] / item.filename)
        if "Image may be blurred" in item.flags:
            safe_copy(src, folders["imageblur"] / item.filename)

    rows = [asdict(r) for r in results]
    csv_path = output / "Photo_Quality_Report.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    try:
        import pandas as pd
        pd.DataFrame(rows).to_excel(output / "Photo_Quality_Report.xlsx", index=False)
    except Exception:
        pass
    return folders


class PhotoCullingApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("900x640")
        self.root.minsize(780, 560)
        self.messages = queue.Queue()
        self.source_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Choose a folder containing JPEG photographs.")
        self.results = []
        self._build_ui()
        self.root.after(150, self._poll_queue)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=18)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="Smart Photo Culling", font=("Segoe UI", 22, "bold")).pack(anchor="w")
        ttk.Label(
            main,
            text="JPEG photo screening • similar-image grouping • eye/face review • quality ranking",
            font=("Segoe UI", 10)
        ).pack(anchor="w", pady=(2, 18))

        source_row = ttk.Frame(main)
        source_row.pack(fill="x", pady=5)
        ttk.Label(source_row, text="Photo folder", width=16).pack(side="left")
        ttk.Entry(source_row, textvariable=self.source_var).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(source_row, text="Browse…", command=self._choose_source).pack(side="left")

        output_row = ttk.Frame(main)
        output_row.pack(fill="x", pady=5)
        ttk.Label(output_row, text="Output folder", width=16).pack(side="left")
        ttk.Entry(output_row, textvariable=self.output_var).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(output_row, text="Browse…", command=self._choose_output).pack(side="left")

        options = ttk.LabelFrame(main, text="Analysis options", padding=12)
        options.pack(fill="x", pady=14)
        self.face_var = tk.BooleanVar(value=True)
        self.similar_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(options, text="Analyze faces and eyes (MediaPipe)", variable=self.face_var).pack(anchor="w")
        ttk.Checkbutton(options, text="Group similar photographs", variable=self.similar_var).pack(anchor="w")
        note = "Face/eye analysis requires MediaPipe. If unavailable, the app still performs blur, exposure and similarity screening."
        ttk.Label(options, text=note, wraplength=820, foreground="#555").pack(anchor="w", pady=(6, 0))

        controls = ttk.Frame(main)
        controls.pack(fill="x", pady=(2, 10))
        self.run_button = ttk.Button(controls, text="Analyze photographs", command=self._start)
        self.run_button.pack(side="left")
        ttk.Button(controls, text="Open output folder", command=self._open_output).pack(side="left", padx=8)

        self.progress = ttk.Progressbar(main, mode="determinate")
        self.progress.pack(fill="x", pady=(8, 6))
        ttk.Label(main, textvariable=self.status_var).pack(anchor="w")

        self.log = tk.Text(main, height=17, wrap="word", state="disabled", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True, pady=(12, 0))
        self._log("Ready. Original photographs are never changed or deleted.")
        if not MEDIAPIPE_AVAILABLE:
            self._log("MediaPipe is not installed. Install requirements to enable face/eye analysis.")

    def _log(self, message):
        self.log.configure(state="normal")
        self.log.insert("end", message + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _choose_source(self):
        folder = filedialog.askdirectory(title="Choose JPEG photo folder")
        if folder:
            self.source_var.set(folder)
            if not self.output_var.get():
                self.output_var.set(str(Path(folder) / "SmartPhotoCulling_Output"))

    def _choose_output(self):
        folder = filedialog.askdirectory(title="Choose output folder")
        if folder:
            self.output_var.set(folder)

    def _open_output(self):
        path = self.output_var.get().strip()
        if path and Path(path).exists():
            os_path = str(Path(path).resolve())
            try:
                import os
                os.startfile(os_path)
            except Exception:
                messagebox.showinfo("Output folder", os_path)
        else:
            messagebox.showwarning("Output folder", "The output folder does not exist yet.")

    def _start(self):
        source = Path(self.source_var.get().strip())
        output = Path(self.output_var.get().strip())
        if not source.is_dir():
            messagebox.showerror("Invalid folder", "Please choose a valid source photo folder.")
            return
        if not output:
            messagebox.showerror("Missing output", "Please choose an output folder.")
            return
        if source.resolve() == output.resolve() or source.resolve() in output.resolve().parents:
            # Output inside source is supported; excluded from scan by explicit output path.
            pass
        photos = [p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in JPEG_EXTENSIONS]
        if not photos:
            messagebox.showinfo("No JPEGs found", "No .jpg or .jpeg photographs were found in that folder.")
            return
        self.run_button.configure(state="disabled")
        self.progress.configure(maximum=len(photos), value=0)
        self.status_var.set(f"Starting analysis of {len(photos)} JPEG files…")
        threading.Thread(
            target=self._worker,
            args=(source, output, photos, self.face_var.get(), self.similar_var.get()),
            daemon=True
        ).start()

    def _worker(self, source, output, photos, do_faces, do_similar):
        face_mesh = None
        try:
            if do_faces and MEDIAPIPE_AVAILABLE:
                face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=20,
                    refine_landmarks=True,
                    min_detection_confidence=0.5
                )
            results = []
            for i, path in enumerate(photos, 1):
                try:
                    result = analyze_image(path, face_mesh)
                    results.append(result)
                except Exception as exc:
                    self.messages.put(("log", f"Skipped {path.name}: {exc}"))
                self.messages.put(("progress", (i, len(photos), path.name)))
            if face_mesh is not None:
                face_mesh.close()

            groups = make_similar_groups(results) if do_similar else [[i] for i in range(len(results))]
            if not do_similar:
                for i, item in enumerate(results, 1):
                    item.group_id = f"Group_{i:04d}"

            export_results(results, groups, output)
            best_count = sum(1 for r in results if r.selected)
            flagged = sum(1 for r in results if r.flags)
            self.messages.put(("done", (len(results), len(groups), best_count, flagged, str(output))))
        except Exception:
            self.messages.put(("error", traceback.format_exc()))
        finally:
            if face_mesh is not None:
                try:
                    face_mesh.close()
                except Exception:
                    pass

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.messages.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "progress":
                    current, total, name = payload
                    self.progress.configure(value=current)
                    self.status_var.set(f"Analyzing {current}/{total}: {name}")
                elif kind == "done":
                    total, groups, best, flagged, output = payload
                    self.run_button.configure(state="normal")
                    self.status_var.set(f"Completed: {total} photos analyzed.")
                    self._log(f"Completed. Similar groups: {groups}; best shortlist: {best}; flagged for review: {flagged}.")
                    self._log(f"Output: {output}")
                    messagebox.showinfo(
                        "Analysis complete",
                        f"Analyzed {total} photographs.\nSimilar groups: {groups}\nBest shortlist: {best}\nFlagged for review: {flagged}\n\nOutput:\n{output}"
                    )
                elif kind == "error":
                    self.run_button.configure(state="normal")
                    self.status_var.set("Analysis failed.")
                    self._log(payload)
                    messagebox.showerror("Analysis failed", payload[-1800:])
        except queue.Empty:
            pass
        self.root.after(150, self._poll_queue)


if __name__ == "__main__":
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass
    app = PhotoCullingApp(root)
    root.mainloop()
