"""The wrist camera on the chat page (real arm): a check, the white balance and an MJPEG stream.

Standard library only (the chat page runs without OpenCV): v4l2-ctl for the check and the controls, ffmpeg copying the
camera's own MJPEG frames (no decoding). The stream opens when the page turns the view on and closes when it turns it
off or the page goes away; one viewer at a time (the device is exclusive).

White balance: auto by default. On the lab PC (12/02) a fixed 4600 K turned the white desk cyan-green and the pink tray
white (the 12/01 recordings, taken after tools/lab_day.sh wristcam, look the same); auto gave a grey desk and a pink
tray. wb=<K> fixes it instead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading

SOI, EOI = b"\xff\xd8", b"\xff\xd9"


class WristCam:
    def __init__(self, device: str | None, width: int = 640, height: int = 480, fps: int = 30, wb: int | None = None):
        self.device, self.width, self.height, self.fps, self.wb = device, width, height, fps, wb
        self.lock = threading.Lock()          # one stream at a time

    def status(self) -> dict:
        """Is the camera there? Checked each time the view is turned on (a replug changes nothing here)."""
        if not self.device:
            return {"connected": False, "reason": "沒有設定腕部相機"}
        if not os.path.exists(self.device):
            return {"connected": False, "reason": "尚未接上相機"}
        if not shutil.which("v4l2-ctl") or not shutil.which("ffmpeg"):
            return {"connected": False, "reason": "這台電腦缺少 v4l2-ctl 或 ffmpeg"}
        r = subprocess.run(["v4l2-ctl", "-d", self.device, "--info"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return {"connected": False, "reason": "尚未接上相機"}
        if self.lock.locked():
            return {"connected": False, "reason": "腕部相機已經在另一個頁面開著"}
        return {"connected": True, "reason": ""}

    def fix_white_balance(self):
        """Auto white balance (wb None) or a fixed temperature; the camera keeps the last setting, so set it each time."""
        run = lambda *c: subprocess.run(["v4l2-ctl", "-d", self.device, *c], capture_output=True, timeout=5)  # noqa: E731
        if self.wb is None:
            run("-c", "white_balance_automatic=1")
        else:
            run("-c", "white_balance_automatic=0")
            run("-c", f"white_balance_temperature={self.wb}")

    def frames(self):
        """JPEG frames until the caller stops iterating (generator close ends ffmpeg). Raises RuntimeError when busy or
        when the camera gives nothing."""
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("腕部相機已經在另一個頁面開著")
        proc = None
        try:
            self.fix_white_balance()
            proc = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-f", "v4l2", "-input_format", "mjpeg",
                 "-video_size", f"{self.width}x{self.height}", "-framerate", str(self.fps), "-i", self.device,
                 "-c:v", "copy", "-f", "mjpeg", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.fix_white_balance()          # again once streaming: some cameras reset controls on open
            buf = b""
            while True:
                chunk = proc.stdout.read(65536)
                if not chunk:
                    err = proc.stderr.read().decode(errors="replace").strip()
                    raise RuntimeError(f"腕部相機沒有畫面（{err[-200:] or 'ffmpeg 結束'}）")
                buf += chunk
                while True:
                    a = buf.find(SOI)
                    b = buf.find(EOI, a + 2) if a >= 0 else -1
                    if a < 0 or b < 0:
                        break
                    yield buf[a:b + 2]
                    buf = buf[b + 2:]
                if len(buf) > 4_000_000:      # no frame boundary in 4 MB: not MJPEG
                    buf = b""
        finally:
            if proc is not None:
                proc.kill()
                proc.wait(timeout=5)
            self.lock.release()
