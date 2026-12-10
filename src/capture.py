from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

try:
    import mss

    HAS_MSS = True
except ImportError:
    mss = None
    HAS_MSS = False


@dataclass
class SimulatedSceneSpec:
    """Ground-truth specification used to render realistic 640x360 GUI/combat frames."""

    ui_state: str = "COMBAT_ACTIVE"  # LOBBY | MISSION_SELECT | COMBAT_ACTIVE | REWARD_MODAL | ANOMALY_POPUP
    hp_ratio: float = 0.85
    hazard_active: bool = False
    proc_buff_active: bool = False
    energy_count: int = 120


class SyntheticEnvironmentSimulator:
    """
    Deterministic 640x360 BGR frame renderer simulating multi-stage GUI workflows,
    real-time combat HUD elements (HP bar, proc icon, AoE danger telegraph),
    OCR numeric readouts, and unexpected modal popups.
    """

    def __init__(self, width: int = 640, height: int = 360) -> None:
        self.width = width
        self.height = height

    def render(self, spec: SimulatedSceneSpec) -> np.ndarray:
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        if spec.ui_state == "LOBBY":
            # Deep navy-slate lobby background + bottom-right banner
            frame[:] = (58, 36, 22)  # BGR
            cv2.rectangle(frame, (440, 270), (615, 335), (195, 110, 30), -1)
            cv2.putText(frame, "ENTER MISSION", (455, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        elif spec.ui_state == "MISSION_SELECT":
            # Teal mission selection cards + top-left energy readout
            frame[:] = (72, 68, 24)
            cv2.rectangle(frame, (50, 85), (270, 260), (145, 130, 40), -1)
            cv2.rectangle(frame, (310, 85), (530, 260), (175, 155, 50), -1)
            cv2.putText(
                frame,
                f"ENERGY {spec.energy_count}",
                (24, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (240, 250, 255),
                2,
            )

        elif spec.ui_state == "COMBAT_ACTIVE":
            # Dark stone arena floor
            frame[:] = (34, 34, 38)

            # 1. Player HP bar ROI: x=[20, 220], y=[18, 36]
            cv2.rectangle(frame, (20, 18), (220, 36), (45, 45, 50), -1)
            hp_clamped = float(np.clip(spec.hp_ratio, 0.0, 1.0))
            fill_x = 20 + int(round(200 * hp_clamped))
            if fill_x > 20:
                # Vivid green in BGR (Hue ~ 60 in OpenCV HSV)
                cv2.rectangle(frame, (20, 18), (fill_x, 36), (40, 225, 40), -1)

            # 2. Custom-gear proc buff icon ROI: x=[240, 276], y=[14, 46]
            if spec.proc_buff_active:
                # Vivid gold/yellow in BGR (Hue ~ 28 in OpenCV HSV)
                cv2.rectangle(frame, (240, 14), (276, 46), (20, 215, 250), -1)
            else:
                cv2.rectangle(frame, (240, 14), (276, 46), (55, 55, 60), -1)

            # 3. Player proximity danger ROI: x=[260, 380], y=[130, 250]
            if spec.hazard_active:
                # Telegraphed high-saturation magenta/red AoE warning circle
                cv2.circle(frame, (320, 190), 46, (180, 25, 240), -1)

            # HUD Timer text for async OCR ROI: x=[510, 625], y=[12, 44]
            cv2.putText(frame, "02:45", (525, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 240), 2)

        elif spec.ui_state == "REWARD_MODAL":
            # Warm amber/gold victory reward banner
            frame[:] = (30, 82, 125)
            cv2.rectangle(frame, (150, 90), (490, 270), (45, 175, 235), -1)
            cv2.putText(frame, "STAGE CLEAR", (225, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 30), 2)

        elif spec.ui_state == "ANOMALY_POPUP":
            # High-contrast crimson/white network disconnect modal
            frame[:] = (25, 25, 115)
            cv2.rectangle(frame, (130, 85), (510, 275), (245, 245, 250), -1)
            cv2.rectangle(frame, (130, 85), (510, 130), (35, 35, 220), -1)
            cv2.putText(frame, "NETWORK ERROR", (205, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return frame


class ScreenCapture:
    """
    Low-latency screen capture engine using `mss` for live desktop regions
    or SyntheticEnvironmentSimulator for deterministic offline execution.
    """

    def __init__(
        self,
        region: dict[str, int] | None = None,
        dry_run: bool = True,
    ) -> None:
        self.region = region or {"top": 0, "left": 0, "width": 640, "height": 360}
        self.dry_run = dry_run
        self._simulator = SyntheticEnvironmentSimulator(
            width=self.region["width"],
            height=self.region["height"],
        )
        self._sct = mss.mss() if (not dry_run and HAS_MSS) else None

    def grab(self, sim_spec: SimulatedSceneSpec | None = None) -> np.ndarray:
        if self.dry_run or self._sct is None:
            return self._simulator.render(sim_spec or SimulatedSceneSpec())

        raw = np.asarray(self._sct.grab(self.region), dtype=np.uint8)
        # Drop alpha channel (BGRA -> BGR)
        return raw[:, :, :3]
