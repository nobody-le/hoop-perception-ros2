# Model

`hoop.onnx` — YOLOv8n hoop detector exported for ONNX Runtime.

- Input: `1x3x640x640`, RGB, 0..1
- Class: `hoop`
- Size: 12,746,109 bytes
- SHA256: `b406e7217c55952a3c127d93fff5a79495d29f79b721219f54688fe626ba8265`
- Inference: 4x rotation TTA in the offline/live pipeline; 1x TTA for the fast view.
- Training data is not included (lab images and labels).

The model is the v3neg run used for the frozen `releases/hoop_live_v3neg_tta4_20261205`
snapshot.
