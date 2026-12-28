"""PP-OCRv5 Mobile for horizontal desktop text. Images stay on this machine."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE = ROOT / "demo.png"


def load_image(path):
    data = Path(path).read_bytes()
    if not data:
        raise ValueError("空文件")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码图像")
    return image


def session(kind, backend, threads):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if backend == "dml":
        opts.enable_mem_pattern = False
        providers.insert(0, "DmlExecutionProvider")
    net = ort.InferenceSession(
        str(ROOT / "models" / kind / "inference.onnx"),
        sess_options=opts,
        providers=providers,
    )
    if net.get_providers()[0] != providers[0]:
        raise RuntimeError(f"请求的后端 {backend} 不可用，试试 --backend cpu")
    return net


class ScreenOCR:
    """Reuse a single instance in a worker. read() takes a BGR uint8 frame."""

    def __init__(self, backend="mixed", threads=4, limit=1600):
        if (
            backend not in ("cpu", "dml", "mixed")
            or not 1 <= threads <= 32
            or not 128 <= limit <= 4096
        ):
            raise ValueError("检查 backend、threads 和 limit")
        self.backend = backend
        self.limit = limit
        self.det = session("det", "dml" if backend == "mixed" else backend, threads)
        self.rec = session("rec", "cpu" if backend == "mixed" else backend, threads)
        rec_cfg = (ROOT / "models" / "rec" / "inference.yml").read_text(encoding="utf8")
        chars = yaml.load(
            rec_cfg, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        )["PostProcess"]["character_dict"]
        self.chars = [""] + chars + [" "]
        if len(self.chars) != self.rec.get_outputs()[0].shape[-1]:
            raise ValueError("识别模型与字典不兼容")
        self.mean = np.array([0.485, 0.456, 0.406], np.float32) * 255
        self.scale = 1 / (np.array([0.229, 0.224, 0.225], np.float32) * 255)

    def detect(self, image):
        h, w = image.shape[:2]
        ratio = min(1, self.limit / max(h, w))
        dh, dw = [max(32, round(d * ratio / 32) * 32) for d in (h, w)]
        small = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_LINEAR)
        tensor = (small.astype(np.float32) - self.mean) * self.scale
        data = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
        pred = self.det.run(None, {"x": data})[0][0, 0]
        contours, _ = cv2.findContours(
            (pred > 0.3).astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes = []
        sx, sy = w / dw, h / dh
        for c in contours[:1000]:
            x, y, a, b = cv2.boundingRect(c)
            if min(a, b) < 3:
                continue
            mask = np.zeros((b, a), dtype=np.uint8)
            cv2.drawContours(mask, [c], -1, 1, -1, offset=(-x, -y))
            if cv2.mean(pred[y : y + b, x : x + a], mask)[0] < 0.6:
                continue
            # Axis-aligned DB expansion for horizontal text on a screen.
            pad = 1.5 * a * b / (2 * (a + b))
            box = (
                max(0, round((x - pad) * sx)),
                max(0, round((y - pad) * sy)),
                min(w, round((x + a + pad) * sx)),
                min(h, round((y + b + pad) * sy)),
            )
            if box[2] > box[0] and box[3] > box[1]:
                boxes.append(box)
        return boxes

    def recognize(self, crops):
        """Recognize an ordered list of single-line image regions (no detection)."""
        out = [None] * len(crops)
        widths = [
            max(1, min(2048, math.ceil(48 * c.shape[1] / c.shape[0]))) for c in crops
        ]
        order = sorted(range(len(crops)), key=widths.__getitem__)
        for start in range(0, len(order), 8):
            ids = order[start : start + 8]
            width = max(64, math.ceil(widths[ids[-1]] / 32) * 32)
            batch = np.zeros((len(ids), 3, 48, width), dtype=np.float32)
            for j, i in enumerate(ids):
                img = cv2.resize(
                    crops[i], (widths[i], 48), interpolation=cv2.INTER_LINEAR
                )
                batch[j, :, :, : widths[i]] = (
                    img.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1
                )
            scores = self.rec.run(None, {"x": batch})[0]
            symbols = scores.argmax(axis=2)
            for j, i in enumerate(ids):
                codes = symbols[j]
                keep = np.flatnonzero(
                    (codes != 0) & np.r_[True, codes[1:] != codes[:-1]]
                )
                text = "".join(self.chars[k] for k in codes[keep]).strip()
                confidence = (
                    float(scores[j, keep, codes[keep]].mean()) if len(keep) else 0
                )
                out[i] = (text, round(confidence, 4))
        return out

    def read(self, image, roi=None):
        t = perf_counter()
        h, w = image.shape[:2]
        l, u, r, b = roi if roi is not None else (0, 0, w, h)
        if not (0 <= l < r <= w and 0 <= u < b <= h):
            raise ValueError("区域应为原图范围内的 left top right bottom")
        view = image[u:b, l:r]
        boxes = self.detect(view)
        middle = perf_counter()
        crops = [view[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
        lines = []
        for (x1, y1, x2, y2), (text, conf) in zip(boxes, self.recognize(crops)):
            if text:
                lines.append(
                    dict(
                        text=text, confidence=conf, box=[x1 + l, y1 + u, x2 + l, y2 + u]
                    )
                )
        lines.sort(key=lambda line: (line["box"][1], line["box"][0]))
        end = perf_counter()
        return dict(
            model="PP-OCRv5_mobile",
            backend=self.backend,
            width=w,
            height=h,
            det_ms=round((middle - t) * 1000, 2),
            rec_ms=round((end - middle) * 1000, 2),
            total_ms=round((end - t) * 1000, 2),
            lines=lines,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    p.add_argument("--backend", choices=["cpu", "dml", "mixed"], default="mixed")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=1600)
    p.add_argument(
        "--roi", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM")
    )
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    t = perf_counter()
    engine = ScreenOCR(args.backend, args.threads, args.limit)
    load_ms = round((perf_counter() - t) * 1000, 2)
    result = engine.read(load_image(args.image), args.roi)
    result["load_ms"] = load_ms
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
        return
    print(
        f"PP-OCRv5 Mobile / {args.backend}  加载 {load_ms} ms   OCR {result['total_ms']} ms"
    )
    print("识别框（左、上、右、下）  置信度  文字")
    for line in result["lines"]:
        print(f"{str(line['box']):<25} {line['confidence']:.3f}  {line['text']}")
    print(f"共 {len(result['lines'])} 个文本框")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"OCR 出错：{exc}", file=sys.stderr)
        sys.exit(1)
