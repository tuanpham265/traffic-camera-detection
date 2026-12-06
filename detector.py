"""YOLOv8n trained on COCO, exported to ONNX and run with onnxruntime: no PyTorch inside the service."""
import cv2
import numpy as np
import onnxruntime as ort

# the COCO classes of road users and traffic lights (class number -> name)
TRAFFIC = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 9: "traffic light"}


class Detector:
    def __init__(self, path, threads=2, conf=0.25, iou=0.7):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.h, self.w = self.session.get_inputs()[0].shape[2:]      # 384 x 640: the input of the network
        self.conf, self.iou = conf, iou

    def letterbox(self, img):
        """Scale the frame to fit the input, keep the aspect ratio, fill the rest with gray."""
        h, w = img.shape[:2]
        r = min(self.h / h, self.w / w)
        nh, nw = round(h * r), round(w * r)
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        out = np.full((self.h, self.w, 3), 114, np.uint8)
        out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return out, r, left, top

    def candidates(self, img):
        """The boxes of the network with a score above conf: x, y, width, height in pixels of the frame."""
        small, r, left, top = self.letterbox(img)
        x = small[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255     # 1 x 3 x 384 x 640, RGB
        out = self.session.run(None, {self.input: x})[0][0].T                       # 5040 x 84
        cls = out[:, 4:].argmax(1)                             # the best of the 80 class scores
        score = out[:, 4:].max(1)
        keep = (score > self.conf) & np.isin(cls, list(TRAFFIC))
        cx, cy, bw, bh = out[keep, :4].T                       # centre, width, height in the input
        boxes = np.stack([(cx - bw / 2 - left) / r, (cy - bh / 2 - top) / r, bw / r, bh / r], 1)
        return boxes, score[keep], cls[keep]

    def detect(self, img):
        """A BGR frame -> a list of boxes {label, score, box: [x1, y1, x2, y2] in pixels of the frame}."""
        boxes, score, cls = self.candidates(img)
        shifted = boxes.copy()
        shifted[:, :2] += cls[:, None] * 10_000                # boxes of different classes never overlap
        keep = cv2.dnn.NMSBoxes(shifted.tolist(), score.tolist(), self.conf, self.iou)
        h, w = img.shape[:2]
        result = []
        for i in np.array(keep).reshape(-1):
            x, y, bw, bh = boxes[i]
            corners = np.clip([x, y, x + bw, y + bh], 0, [w, h, w, h])
            result.append({"label": TRAFFIC[int(cls[i])], "score": round(float(score[i]), 3),
                           "box": [round(float(v), 1) for v in corners]})
        return result
