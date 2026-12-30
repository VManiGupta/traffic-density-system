"""Ground-plane calibration: converts image pixels to metres on the road.

A pinhole camera at height ``H`` looks down at a flat road. All it takes to
recover the geometry is the horizon row and one known width:

* the metric size of a pixel grows towards the horizon --
  ``m_per_px(y) = base * (reference_y - horizon_y) / (y - horizon_y)``
* distance *along* the road is foreshortened more strongly than width, so it
  is computed from the viewing angle: ``D(y) = H / tan(angle below horizon)``

The focal length is ``zoom * frame width``: 1.0 is a normal wide camera (about
53 degrees), 3.0 a telephoto shot. It only affects distance along the road.
"""
import math


class PPMCalibrator:
    def __init__(self, reference_y_frac=0.85, lane_width_px=180.0,
                 lane_width_m=3.5, frame_height=720.0, frame_width=None,
                 horizon_y_frac=0.0, zoom=1.0):
        self.frame_width = None
        self.zoom = 1.0
        self.reference_y_frac = self.lane_width_px = self.lane_width_m = 0.0
        self.horizon_y_frac = 0.0
        self.frame_height = 0.0
        self.set_geometry(reference_y_frac, lane_width_px, lane_width_m,
                          frame_height, frame_width, horizon_y_frac, zoom)

    def set_geometry(self, reference_y_frac=None, lane_width_px=None,
                     lane_width_m=None, frame_height=None, frame_width=None,
                     horizon_y_frac=None, zoom=None) -> None:
        """Update calibration live. Nothing changes if any value is invalid."""
        def pick(new, old):
            return old if new is None else float(new)
        ref = pick(reference_y_frac, self.reference_y_frac)
        px = pick(lane_width_px, self.lane_width_px)
        m = pick(lane_width_m, self.lane_width_m)
        h = pick(frame_height, self.frame_height)
        w = pick(frame_width, self.frame_width)
        hz = pick(horizon_y_frac, self.horizon_y_frac)
        z = pick(zoom, self.zoom)
        if z <= 0:
            raise ValueError("zoom must be > 0")
        if not 0 < ref <= 1:
            raise ValueError("reference_y_frac must be in (0, 1]")
        if px <= 0:
            raise ValueError("lane_width_px must be > 0")
        if m <= 0:
            raise ValueError("lane_width_m must be > 0")
        if h <= 0:
            raise ValueError("frame_height must be > 0")
        if hz >= ref - 0.05:
            raise ValueError("horizon must be above the reference row")
        self.reference_y_frac, self.lane_width_px, self.lane_width_m = ref, px, m
        self.frame_height, self.frame_width, self.horizon_y_frac = h, w, hz
        self.zoom = z

        self.reference_y = ref * h
        self.horizon_y = hz * h
        self.base_ppm = m / px
        width = w or h * 16.0 / 9.0
        self._focal = width * z
        self._cx = width / 2.0
        self._cy = h / 2.0
        self._tilt = math.atan((self._cy - self.horizon_y) / self._focal)
        self._cam_h = (self.base_ppm * math.cos(self._tilt)
                       * (self.reference_y - self.horizon_y))

    def _clamp(self, y: float) -> float:
        return max(float(y), self.horizon_y + 0.02 * self.frame_height)

    def ppm_at(self, y: float) -> float:
        """Metres per pixel across the road at image row ``y``."""
        y = self._clamp(y)
        return self.base_ppm * (self.reference_y - self.horizon_y) / (y - self.horizon_y)

    def to_meters(self, px: float, y: float) -> float:
        return float(px) * self.ppm_at(y)

    def to_ground(self, x: float, y: float):
        """Image point -> (across, along) position on the road in metres."""
        y = self._clamp(y)
        angle = self._tilt + math.atan((y - self._cy) / self._focal)
        return ((float(x) - self._cx) * self.ppm_at(y),
                self._cam_h / math.tan(max(angle, 1e-3)))

    def metres_per_row(self, y: float) -> float:
        """Road length covered by one pixel row: the speed noise at ``y``."""
        return abs(self.to_ground(self._cx, y)[1] - self.to_ground(self._cx, y + 1)[1])
