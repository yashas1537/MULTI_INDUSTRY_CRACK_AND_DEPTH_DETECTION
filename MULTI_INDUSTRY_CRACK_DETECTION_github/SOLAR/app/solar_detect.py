"""SOLAR defect detection with a YOLO11 DETECTION model (boxes, 6 classes).

Classes (from the user's own Roboflow dataset, CC BY 4.0):
  Bird Drop, Defective, Dusty, Non Defective, Physical Damage, Snow
'Non Defective' marks a healthy panel: it is NOT counted as a defect.
numpy / OpenCV only here (the YOLO model object is passed in by the caller).
"""
import cv2
import numpy as np

CLASSES = ["Bird Drop", "Defective", "Dusty", "Non Defective", "Physical Damage", "Snow"]
HEALTHY = "Non Defective"
# box colours (BGR) - each class also has its text label on the picture, so colour is never the only cue
CLASS_BGR = {"Bird Drop": (180, 105, 255), "Defective": (0, 140, 255), "Dusty": (60, 160, 200),
             "Non Defective": (80, 175, 40), "Physical Damage": (40, 40, 220), "Snow": (230, 200, 90)}
CLASS_HEX = {k: "#%02x%02x%02x" % (v[2], v[1], v[0]) for k, v in CLASS_BGR.items()}
# simple meaning of each class (shown in the app and the report)
CLASS_MEANING = {
    "Bird Drop": "bird droppings on the glass (soiling - cleaning)",
    "Defective": "a panel that looks faulty as a whole (broken, stained, discoloured or covered) - in the training "
                 "data this box usually covers the whole panel",
    "Dusty": "dust / dirt layer on the glass (soiling - cleaning)",
    "Non Defective": "a panel that looks healthy (not a defect)",
    "Physical Damage": "visible physical damage: broken or star-cracked glass (hail / impact), cell cracks or burn marks",
    "Snow": "snow on the panel (blocks light until it melts or is removed)",
}


def _region(cx, cy, w, h):
    v = "top" if cy < h / 3 else "bottom" if cy > 2 * h / 3 else "middle"
    hz = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "centre"
    return "centre" if (v, hz) == ("middle", "centre") else f"{v}-{hz}"


def boxes_to_info(boxes, w, h, conf_thr, source=""):
    """boxes = list of (class_name, conf, x1, y1, x2, y2). Returns (union mask of DEFECT boxes, info dict)."""
    defects, healthy = [], []
    mask = np.zeros((h, w), bool)
    for name, conf, x1, y1, x2, y2 in sorted(boxes, key=lambda b: -b[1]):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        d = {"class": name, "confidence": round(float(conf), 3),
             "bbox_xyxy": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
             "location": _region((x1 + x2) / 2, (y1 + y2) / 2, w, h),
             "box_w_px": int(round(x2 - x1)), "box_h_px": int(round(y2 - y1)),
             "box_area_pct": round(100 * (x2 - x1) * (y2 - y1) / (w * h), 2)}
        (healthy if name == HEALTHY else defects).append(d)
        if name != HEALTHY:
            mask[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
    counts = {c: sum(1 for d in defects if d["class"] == c) for c in CLASSES if c != HEALTHY}
    area = {}
    for c in counts:
        m = np.zeros((h, w), bool)
        for d in defects:
            if d["class"] == c:
                x1, y1, x2, y2 = d["bbox_xyxy"]
                m[y1:y2, x1:x2] = True
        area[c] = round(float(100 * m.sum() / (w * h)), 2)
    for n, d in enumerate(defects, 1):
        d["n"] = n
    info = {"image": str(source), "width": w, "height": h, "confidence_threshold": conf_thr,
            "defect_count": len(defects), "healthy_panel_boxes": len(healthy),
            "class_counts": {c: k for c, k in counts.items() if k},
            "class_area_pct": {c: a for c, a in area.items() if counts[c]},
            "defect_area_percent": round(float(100 * mask.sum() / (w * h)), 2),
            "defects": defects, "healthy": healthy}
    # compatibility names used by storage / history ("crack_count" column = number of defects)
    info["crack_count"] = info["defect_count"]
    return mask, info


def detect(model, img_bgr, conf, source=""):
    """Run the YOLO detection model on a BGR image. Returns (union mask of defect boxes, info dict)."""
    h, w = img_bgr.shape[:2]
    res = model.predict(img_bgr, imgsz=getattr(model, "crack_imgsz", 640), conf=conf, verbose=False)[0]
    names = res.names
    boxes = []
    if res.boxes is not None and len(res.boxes):
        for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                          res.boxes.cls.cpu().numpy().astype(int)):
            boxes.append((names[int(k)], float(c), float(x1), float(y1), float(x2), float(y2)))
    return boxes_to_info(boxes, w, h, conf, source)


def draw_boxes(img_bgr, info, show_healthy=True):
    """Coloured boxes with '#n class conf' labels (healthy panels in thin green)."""
    o = img_bgr.copy()
    h, w = o.shape[:2]
    th = max(2, round(min(h, w) / 300))
    fs = max(0.45, min(h, w) / 1100)
    items = (info.get("healthy", []) if show_healthy else []) + info.get("defects", [])
    for d in items:
        col = CLASS_BGR.get(d["class"], (255, 255, 255))
        x1, y1, x2, y2 = d["bbox_xyxy"]
        healthy = d["class"] == HEALTHY
        cv2.rectangle(o, (x1, y1), (x2, y2), col, 1 if healthy else th)
        label = (f"{d['class']} {d['confidence']:.2f}" if healthy else f"#{d['n']} {d['class']} {d['confidence']:.2f}")
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y1 - 4 if y1 - tht - 6 > 0 else y1 + tht + 4
        cv2.rectangle(o, (x1, ty - tht - 3), (x1 + tw + 4, ty + 3), col, -1)
        cv2.putText(o, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return o


def summary_text(info):
    if not info["defect_count"]:
        return "no defect found" + (f" ({info['healthy_panel_boxes']} healthy panel box(es))"
                                    if info.get("healthy_panel_boxes") else "")
    return ", ".join(f"{k} × {c}" for c, k in info["class_counts"].items())
