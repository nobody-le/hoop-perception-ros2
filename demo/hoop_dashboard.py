#!/usr/bin/env python3
"""Tiny dashboard: live camera + HoopTarget in base_link."""

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from rclpy.node import Node
from hoop_interfaces.msg import HoopTarget

PORT = 8083
STATUS_NAMES = {
    0: "INIT",
    1: "TRACKING",
    2: "DEGRADED",
    3: "LOST",
    4: "INVALID",
    5: "OUT_OF_FOV",
}
SOURCE_NAMES = {
    0: "NONE",
    1: "YOLO_DEPTH",
    2: "YOLO_MONO",
    3: "DEPTH_ONLY",
}
MEASURED_MAX_AGE_MS = 500.0

lock = threading.Lock()
latest = {"ok": False}


def _finite(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def measurement_state(d):
    """Return (state, reason); MEASURED needs a fresh, finite, TRACKING result."""
    if not d.get("ok"):
        return "INVALID", "no data"
    status = d.get("status")
    if status != 1:
        return "INVALID", f"status {d.get('status_name', status)}"
    age = d.get("age_ms")
    if age is None or age > MEASURED_MAX_AGE_MS:
        return "INVALID", "stale"
    stamp_age = d.get("stamp_age_ms")
    if stamp_age is None or stamp_age > MEASURED_MAX_AGE_MS:
        return "INVALID", "stale stamp"
    center = d.get("center") or []
    if len(center) != 3 or any(v is None for v in center):
        return "INVALID", "center not finite"
    return "MEASURED", "ok"


class DashboardNode(Node):
    def __init__(self):
        super().__init__("hoop_dashboard")
        self.create_subscription(
            HoopTarget, "/perception/hoop_target", self.cb, 10
        )
        self.get_logger().info("dashboard target: /perception/hoop_target")

    def cb(self, m):
        now = time.time()
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        data = {
            "ok": True,
            "received": now,
            "stamp": {"sec": m.header.stamp.sec, "nanosec": m.header.stamp.nanosec},
            "stamp_sec": stamp,
            "stamp_age_ms": max(0.0, (now - stamp) * 1000.0),
            "frame_id": m.header.frame_id,
            "center": [_finite(m.center.x), _finite(m.center.y), _finite(m.center.z)],
            "normal": [_finite(m.normal.x), _finite(m.normal.y), _finite(m.normal.z)],
            "confidence": _finite(m.confidence),
            "status": int(m.status),
            "status_name": STATUS_NAMES.get(int(m.status), "UNKNOWN"),
            "source": int(m.source),
            "source_name": SOURCE_NAMES.get(int(m.source), "UNKNOWN"),
            "debug": m.debug,
        }
        with lock:
            latest.clear()
            latest.update(data)


def target_json():
    with lock:
        d = dict(latest)
    now = time.time()
    if d.get("ok"):
        d["age_ms"] = max(0.0, (now - d.pop("received")) * 1000.0)
        d["server_time"] = now
    else:
        d["server_time"] = now
    d["measurement"], d["measurement_reason"] = measurement_state(d)
    d.pop("stamp_sec", None)
    return d


HTML = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hoop Perception · base_link</title>
<style>
  :root{
    --bg:#0b0f14; --panel:#121923; --panel2:#0f1620; --border:#233041;
    --fg:#e6edf3; --muted:#8b9bb0; --accent:#38d39f;
    --green:#38d39f; --amber:#f0b429; --red:#ff5c5c; --orange:#ff8a3d;
    --purple:#b58cff; --gray:#6b7c93;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
  header{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:14px 20px;border-bottom:1px solid var(--border);background:#0d131b}
  h1{font-size:16px;margin:0;font-weight:650;letter-spacing:.2px}
  h1 span{color:var(--accent)}
  .sub{color:var(--muted);font-size:12px}
  main{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(360px,.95fr);gap:16px;padding:16px;max-width:1500px;margin:0 auto}
  @media(max-width:980px){main{grid-template-columns:1fr}}
  .panel{background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:hidden}
  .cam{position:relative;background:#000;min-height:280px;display:flex;align-items:center;justify-content:center}
  .cam img{display:block;width:100%;height:auto;max-height:calc(100vh - 150px);object-fit:contain;background:#000}
  .cam .badge{position:absolute;left:12px;top:12px;background:rgba(0,0,0,.65);border:1px solid rgba(56,211,159,.5);color:var(--green);padding:4px 8px;border-radius:6px;font:600 11px/1 ui-monospace,monospace;letter-spacing:.6px}
  .cam .hint{position:absolute;right:12px;bottom:10px;color:#9fb0c3;background:rgba(0,0,0,.55);padding:3px 7px;border-radius:6px;font:11px/1.2 ui-monospace,monospace}
  .side{display:flex;flex-direction:column;gap:12px}
  .card{background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:14px}
  .row{display:flex;align-items:center;justify-content:space-between;gap:12px}
  .badge-status{display:inline-flex;align-items:center;gap:7px;font:700 13px/1 ui-monospace,monospace;padding:8px 11px;border-radius:999px;border:1px solid transparent}
  .dot{width:8px;height:8px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor}
  .s0{color:var(--gray);background:rgba(107,124,147,.12);border-color:rgba(107,124,147,.35)}
  .s1{color:var(--green);background:rgba(56,211,159,.12);border-color:rgba(56,211,159,.35)}
  .s2{color:var(--amber);background:rgba(240,180,41,.12);border-color:rgba(240,180,41,.35)}
  .s3{color:var(--red);background:rgba(255,92,92,.12);border-color:rgba(255,92,92,.35)}
  .s4{color:var(--purple);background:rgba(181,140,255,.12);border-color:rgba(181,140,255,.35)}
  .s5{color:var(--orange);background:rgba(255,138,61,.12);border-color:rgba(255,138,61,.35)}
  .xyz{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px}
  .xyz .v{background:#0b121a;border:1px solid var(--border);border-radius:8px;padding:12px 10px}
  .xyz .k{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.8px}
  .xyz .n{font:650 24px/1.1 ui-monospace,SFMono-Regular,Consolas,monospace;margin-top:6px;white-space:nowrap}
  .xyz .u{color:var(--muted);font-size:11px;margin-left:3px}
  table{width:100%;border-collapse:collapse}
  td{padding:6px 0;vertical-align:top;border-bottom:1px solid rgba(35,48,65,.6)}
  td:first-child{color:var(--muted);width:42%}
  td:last-child{text-align:right;font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
  tr:last-child td{border-bottom:0}
  code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;color:#bcd0e5;word-break:break-word}
  .bar{height:8px;background:#0b121a;border:1px solid var(--border);border-radius:999px;overflow:hidden;margin-top:8px}
  .bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,#2bbf8d,#5fe3b8);transition:width .12s linear}
  .muted{color:var(--muted)}
  .big{font:650 20px/1.2 ui-monospace,SFMono-Regular,Consolas,monospace}
  .stamp{font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;color:#bcd0e5}
  .foot{padding:0 20px 18px;color:#6f8197;font-size:11px}
  .err{color:var(--red)}
</style>
</head>
<body>
<header>
  <div>
    <h1>HOOP <span>PERCEPTION</span> <span class="sub">/perception/hoop_target</span></h1>
    <div class="sub">camera 8082 · target frame <b id="frame">base_link</b> · rim Ø 0.47 m</div>
  </div>
  <div class="sub" id="conn">connecting…</div>
</header>
<main>
  <section class="panel cam">
    <img id="cam" alt="live camera">
    <div class="badge">LIVE · 8082</div>
    <div class="hint">YOLO + known-diameter mono</div>
  </section>

  <section class="side">
    <div class="card">
      <div class="row">
        <div class="badge-status s3" id="measure"><span class="dot"></span><span id="measureText">INVALID</span></div>
        <div class="sub">age <b id="age">—</b></div>
      </div>
      <div class="xyz">
        <div class="v"><div class="k">X forward</div><div class="n"><span id="x">—</span><span class="u">m</span></div></div>
        <div class="v"><div class="k">Y left</div><div class="n"><span id="y">—</span><span class="u">m</span></div></div>
        <div class="v"><div class="k">Z up</div><div class="n"><span id="z">—</span><span class="u">m</span></div></div>
      </div>
      <div class="row" style="margin-top:12px">
        <span class="muted">distance</span><span class="big" id="dist">—</span>
      </div>
    </div>

    <div class="card">
      <table>
        <tr><td>frame</td><td id="frame2">base_link</td></tr>
        <tr><td>status</td><td id="status">—</td></tr>
        <tr><td>stamp</td><td id="stamp">—</td></tr>
        <tr><td>stamp age</td><td id="stage">—</td></tr>
        <tr><td>source</td><td id="source">—</td></tr>
        <tr><td>normal</td><td id="normal">—</td></tr>
        <tr><td>confidence</td><td id="conf">—</td></tr>
      </table>
      <div class="bar"><i id="confbar"></i></div>
      <div style="margin-top:10px" class="muted">debug</div>
      <code id="debug">—</code>
    </div>
  </section>
</main>
<div class="foot">base_link is the camera mount frame for this demo; replace the static base_link → astra_s_link transform with the robot extrinsic for deployment.</div>

<script>
const cam = document.getElementById('cam');
cam.src = 'http://' + location.hostname + ':8082/stream';

const S = {0:'INIT',1:'TRACKING',2:'DEGRADED',3:'LOST',4:'INVALID',5:'OUT_OF_FOV'};
const $ = id => document.getElementById(id);
let lastOk = false;

function fmt(v, d=3){ return (v===null || v===undefined || !isFinite(v)) ? '—' : Number(v).toFixed(d); }
function setMeasure(state, reason){
  const ok = state === 'MEASURED';
  const el = $('measure');
  el.className = 'badge-status ' + (ok ? 's1' : 's3');
  el.title = reason || '';
  $('measureText').textContent = ok ? 'MEASURED' : 'INVALID';
}
function stampText(s){
  if(!s) return '—';
  const d = new Date(s.sec*1000 + s.nanosec/1e6);
  return d.toLocaleTimeString([], {hour12:false}) + '.' + String(d.getMilliseconds()).padStart(3,'0');
}
async function poll(){
  try{
    const r = await fetch('/target', {cache:'no-store'});
    const d = await r.json();
    $('conn').textContent = 'target /perception/hoop_target';
    $('conn').className = 'sub';
    if(!d.ok){
      lastOk = false;
      setMeasure('INVALID', 'no data');
      $('status').textContent = 'NO DATA';
      ['x','y','z','dist','conf'].forEach(id => $(id).textContent='—');
      $('confbar').style.width='0%';
      $('age').textContent='—'; $('stage').textContent='—';
      return;
    }
    lastOk = true;
    setMeasure(d.measurement, d.measurement_reason);
    const c = d.center || [null,null,null];
    $('x').textContent = fmt(c[0]);
    $('y').textContent = fmt(c[1]);
    $('z').textContent = fmt(c[2]);
    const all = c.every(v => v!==null && isFinite(v));
    $('dist').textContent = all ? fmt(Math.hypot(c[0],c[1],c[2]),2)+' m' : '—';
    $('status').textContent = d.status_name || S[d.status] || 'UNKNOWN';
    $('frame').textContent = d.frame_id || 'base_link';
    $('frame2').textContent = d.frame_id || 'base_link';
    $('stamp').textContent = stampText(d.stamp);
    $('stage').textContent = d.stamp_age_ms==null ? '—' : d.stamp_age_ms.toFixed(0)+' ms';
    $('age').textContent = d.age_ms==null ? '—' : d.age_ms.toFixed(0)+' ms';
    $('source').textContent = d.source_name || '—';
    const n = d.normal || [null,null,null];
    $('normal').textContent = '[' + n.map(v=>fmt(v,2)).join(', ') + ']';
    $('conf').textContent = d.confidence==null ? '—' : (100*d.confidence).toFixed(0)+'%';
    $('confbar').style.width = (d.confidence==null?0:Math.max(0,Math.min(1,d.confidence))*100)+'%';
    $('debug').textContent = d.debug || '—';
  }catch(e){
    $('conn').textContent = 'dashboard offline';
    $('conn').className = 'sub err';
    setMeasure('INVALID', 'dashboard offline');
    $('status').textContent = 'OFFLINE';
  }
}
poll();
setInterval(poll, 100);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/target"):
            body = json.dumps(target_json()).encode()
            ctype = "application/json"
        elif self.path.startswith("/health"):
            body = b'{"ok":true}'
            ctype = "application/json"
        else:
            body = HTML.encode()
            ctype = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    rclpy.init()
    node = DashboardNode()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"dashboard on {PORT}", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
