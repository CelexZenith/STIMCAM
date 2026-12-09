"""One-Euro temporal filter and 90-degree symmetry angle unwrapping."""

import math


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
    """Adaptive low-pass filter that suppresses static jitter without motion lag."""

    def __init__(
        self,
        min_cutoff: float = 0.5,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(t)
            return float(x)

        dt = max(float(t) - self._t_prev, 1e-4)
        self._t_prev = float(t)

        dx = (float(x) - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat


class AngleUnwrapper:
    """Unwraps cv2.minAreaRect angles across 90-degree symmetry flips."""

    def __init__(self) -> None:
        self._prev: float | None = None

    def unwrap(self, angle_deg: float) -> tuple[float, bool]:
        """Return (unwrapped_angle_deg, swap_wh) relative to previous filtered angle."""
        if self._prev is None:
            self._prev = float(angle_deg)
            return float(angle_deg), False

        delta = ((float(angle_deg) - self._prev + 45.0) % 90.0) - 45.0
        unwrapped = self._prev + delta
        # Check if raw angle differed by an odd multiple of 90 degrees
        k = round((unwrapped - float(angle_deg)) / 90.0)
        swap_wh = (abs(k) % 2) == 1
        return unwrapped, swap_wh

    def commit(self, filtered_angle: float) -> None:
        """Update the reference angle with the filtered output."""
        self._prev = float(filtered_angle)


class TrackFilter:
    """Per-track One-Euro filters for oriented box geometry and distance."""

    def __init__(self, min_cutoff: float = 0.5, beta: float = 0.007) -> None:
        self.cx = OneEuroFilter(min_cutoff, beta)
        self.cy = OneEuroFilter(min_cutoff, beta)
        self.w = OneEuroFilter(min_cutoff, beta)
        self.h = OneEuroFilter(min_cutoff, beta)
        self.angle = OneEuroFilter(min_cutoff, beta)
        self.dist = OneEuroFilter(min_cutoff, beta)
        self.unwrapper = AngleUnwrapper()

    def update(
        self,
        t: float,
        cx: float,
        cy: float,
        w: float,
        h: float,
        angle: float,
        dist: float | None = None,
    ) -> tuple[float, float, float, float, float, float | None]:
        """Filter box center, dimensions, unwrapped angle, and optional distance."""
        unwrapped_a, swap_wh = self.unwrapper.unwrap(angle)
        if swap_wh:
            w, h = h, w
        f_a = self.angle(unwrapped_a, t)
        self.unwrapper.commit(f_a)
        f_cx = self.cx(cx, t)
        f_cy = self.cy(cy, t)
        f_w = self.w(w, t)
        f_h = self.h(h, t)
        f_dist = self.dist(dist, t) if dist is not None else None
        return f_cx, f_cy, f_w, f_h, f_a, f_dist
