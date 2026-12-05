import os, threading, time, cv2, numpy as np, rclpy
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from rclpy.node import Node
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from hoop_yolo.yolo_detector import YoloOnnxDetector

MODEL = os.environ.get("HOOP_MODEL", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hoop.onnx"))
PORT = 8082
CONF = 0.25
WINDOW_S = 0.35
MIN_VOTES = 3
TRACK_VOTES = 2
lock = threading.Lock()
latest = [None]

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def dedup(dets):
    dets = sorted(dets, key=lambda d: (d['score'], (d['x2'] - d['x1']) * (d['y2'] - d['y1'])), reverse=True)
    kept = []
    for cand in dets:
        cx1, cy1, cx2, cy2 = cand['x1'], cand['y1'], cand['x2'], cand['y2']
        carea = (cx2 - cx1) * (cy2 - cy1)
        dup = False
        for idx, k in enumerate(kept):
            kw, kh = k['x2'] - k['x1'], k['y2'] - k['y1']
            karea = kw * kh
            ix1, iy1 = max(cx1, k['x1']), max(cy1, k['y1'])
            ix2, iy2 = min(cx2, k['x2']), min(cy2, k['y2'])
            inter = 0.0
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
            iou_v = inter / (carea + karea - inter) if inter > 0 else 0.0
            ioa_v = inter / min(carea, karea) if inter > 0 else 0.0
            if ioa_v >= 0.5:
                if carea > karea:
                    kept[idx] = cand
                dup = True
                break
            if iou_v >= 0.2:
                dup = True
                break
            w = max(cx2 - cx1, kw)
            h = max(cy2 - cy1, kh)
            w_gap = max(0.0, max(cx1, k['x1']) - min(cx2, k['x2']))
            h_gap = max(0.0, max(cy1, k['y1']) - min(cy2, k['y2']))
            if w_gap <= 0.5 * w and h_gap <= 0.6 * h:
                if carea > karea:
                    kept[idx] = cand
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept

class FastDetector(YoloOnnxDetector):
    def __init__(self):
        super().__init__(MODEL, 640, CONF, 0.45, ['hoop'], rotations=1, tta_min_votes=1)
        import onnxruntime as ort
        self.ort_session = ort.InferenceSession(
            MODEL, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.ort_input = self.ort_session.get_inputs()[0].name

    def detect_fast(self, image):
        return dedup(self._detect_single(image))

class V(Node):
    def __init__(self):
        super().__init__('hoop_live_fast')
        self.br = CvBridge()
        self.det = FastDetector()
        self.create_subscription(Image, '/astra_s/color/image_raw', self.cb, qos_profile_sensor_data)
        self.t0 = time.time()
        self.n = 0
        self.history = deque()
        self.times = deque(maxlen=30)
        self.track = None
        self.track_t = 0.0
        self.prev_center = None
        self.vel = (0.0, 0.0)

    def cb(self, m):
        now = time.time()
        frame = self.br.imgmsg_to_cv2(m, 'bgr8')
        dets = self.det.detect_fast(frame)
        boxes = [(d['x1'], d['y1'], d['x2'], d['y2']) for d in dets]
        self.history.append((now, boxes))
        self.times.append(now)
        while self.history and now - self.history[0][0] > WINDOW_S:
            self.history.popleft()

        confirmed = []
        for d in dets:
            b = (d['x1'], d['y1'], d['x2'], d['y2'])
            votes = sum(1 for _, fr in self.history if any(iou(b, q) > 0.3 for q in fr))
            need = TRACK_VOTES if self.track is not None else MIN_VOTES
            if votes >= need:
                confirmed.append((d, votes))

        if confirmed:
            best = max(confirmed, key=lambda x: x[0]['score'])[0]
            cx = (best['x1'] + best['x2']) * 0.5
            cy = (best['y1'] + best['y2']) * 0.5
            if self.prev_center is not None and now > self.track_t:
                dt = max(1e-3, now - self.track_t)
                vx = (cx - self.prev_center[0]) / dt
                vy = (cy - self.prev_center[1]) / dt
                self.vel = (0.5 * self.vel[0] + 0.5 * vx, 0.5 * self.vel[1] + 0.5 * vy)
            self.prev_center = (cx, cy)
            self.track = (best['x1'], best['y1'], best['x2'], best['y2'])
            self.track_t = now

        for d, votes in confirmed:
            cv2.rectangle(frame, (int(d['x1']), int(d['y1'])), (int(d['x2']), int(d['y2'])), (0, 255, 0), 2)
            cv2.putText(frame, '%.2f (%d)' % (d['score'], votes),
                        (int(d['x1']), max(16, int(d['y1']) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        age = now - self.track_t
        if not confirmed and self.track is not None and age <= 0.30:
            x1, y1, x2, y2 = self.track
            dx, dy = self.vel[0] * age, self.vel[1] * age
            x1, x2, y1, y2 = x1 + dx, x2 + dx, y1 + dy, y2 + dy
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2)
            cv2.putText(frame, 'PRED', (int(x1), max(16, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        self.n += 1
        fps = len(self.times) / max(1e-3, self.times[-1] - self.times[0]) if len(self.times) > 1 else 0.0
        cv2.putText(frame, 'FAST 1xTTA 3acq/2track / %.2fs | dets %d conf %d | fps %.1f' % (
            WINDOW_S, len(dets), len(confirmed), fps), (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with lock:
                latest[0] = jpg.tobytes()

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                while True:
                    with lock:
                        data = latest[0]
                    if data:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                         + str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n')
                    time.sleep(0.08)
            except Exception:
                return
        else:
            html = (b'<html><body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">'
                    b'<div style="padding:6px">HOOP FAST: 1x TTA (GPU), 3 votes / 0.2 s, motion coast</div>'
                    b'<img src="/stream" style="width:100%"></body></html>')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', str(len(html)))
            self.end_headers()
            self.wfile.write(html)
    def log_message(self, *a):
        pass

def serve():
    ThreadingHTTPServer(('0.0.0.0', PORT), H).serve_forever()

if __name__ == '__main__':
    rclpy.init()
    node = V()
    threading.Thread(target=serve, daemon=True).start()
    print('fast live on %d' % PORT, flush=True)
    rclpy.spin(node)
