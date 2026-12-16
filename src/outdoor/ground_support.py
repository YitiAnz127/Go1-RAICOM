"""Confirm a continuous uphill surface using fresh depth and attitude.

Never produces a movement command. A suspected gap, a stale image or a
missing lane keeps priority over these additional checks.
"""
import numpy as np


def supported_rise(x, y, z, lateral):
    """Check the camera footprint, visible support, and local surface continuity."""
    mask = (x > .23) & (x < 1.95) & ((abs(y) < .46) | (abs(lateral) < .42))
    high = mask & (z > .24+.10*np.maximum(0., x-.9))
    if not np.any(high) or not np.isfinite(z[mask]).all():
        return False
    if np.any(x[high] < .724) or np.any(z[mask] > .345) or np.any(z[mask] < -.11):
        return False
    front = (x > .30) & (x < 1.55) & (abs(y) < .35)
    if front.sum() < 36 or np.any(front & (x < .68) & (z > .216)):
        return False
    for lane in (y, lateral):
        for sign in (-1., 1.):
            side = lane*sign
            rail = (side > .012) & (side < .295) & (x > .30) & (x < 1.56)
            if np.count_nonzero(rail) < 9:
                return False
            reach = np.sort(x[rail])
            # The 12-row camera samples the far side of an uphill crest
            # sparsely. Require uninterrupted near support over the full
            # stopping corridor. Distant peaks are checked individually below.
            close = np.minimum(reach,.985)
            if reach[0] > .735 or reach[-1] < .932 or np.max(np.diff(close)) > .319:
                return False
    # Reject stacks of pixels at nearly the same range, including thin upright
    # obstacles. Look a little beyond both lateral boundaries for a blocker.
    flank = (x > .18) & (x < 2.15) & ((abs(y) < .65) | (abs(lateral) < .61))
    if np.max(z[flank]) > .383:
        return False
    points = np.column_stack((x[flank],y[flank],z[flank]))
    top = points[points[:,2]>.177]
    if len(top)==0 or len(top)>120:
        return False
    vec = top[:, None, :] - points[None, :, :]
    radius = np.hypot(vec[...,0],vec[...,1])
    if np.any((radius<.245) & (abs(vec[...,2]) > .034+.93*radius)):
        return False
    # Every raised patch must be supported by a shallower patch in front of it.
    for xx, yy, zz in zip(x[high],y[high],z[high]):
        dx = xx-points[:,0]
        near = (dx > .045) & (dx < .32) & (abs(yy-points[:,1]) < .108)
        if not np.any(near & (abs(zz-points[:,2]) < .067+.45*dx)):
            return False
    f, l, h = x[front], y[front], z[front]
    A = np.column_stack((f,l,np.ones_like(f)))
    coef = np.linalg.lstsq(A,h,rcond=None)[0]
    errors = abs(h-A@coef)
    return bool(-.045 <= coef[0] <= .328 and abs(coef[1]) < .27 and
                abs(coef[2]) < .162 and errors.mean() < .046 and errors.max() < .152)


class GroundSupport:
    def __init__(self, *, rise=True, wait=1.0):
        if not (.75 <= wait <= 12.):
            raise ValueError("Invalid terrain observation interval")
        self.rise = rise
        self.wait = float(wait)
        self.start = -1.
        self.last = -1.
        self.confirm = 0
        self.approvals = 0

    def obstructed(self, o, x, y, z, lateral, upright, detected):
        """Leave braking in place until consecutive current views confirm a rise."""
        if not self.rise:
            return detected
        t = float(o["t"])
        stamp = float(o.get("depth_source_t",t))
        if (not 0. <= t-stamp <= .060 or abs(o["pitch"]) > .21 or
            abs(o["roll"]) > .175 or abs(o["bearing"]) > .52 or
            not np.isfinite([o["pitch"],o["roll"],o["bearing"]]).all()):
            self.confirm = 0
            self.start = self.last = -1.
            return detected
        if stamp-self.last > .123 or stamp <= self.last:
            self.start = -1.
            self.confirm = 0
        self.last = stamp
        if self.start < 0. and not detected:
            return False
        if self.start < 0.:
            self.start = t
        peaks = upright & (z > .24+.10*np.maximum(0.,x-.9))
        if not peaks.any():
            self.confirm = 0
            if not np.any(upright & (z>.211)):
                self.start = -1.
            return False
        if (t-self.start < self.wait or np.mean(o["valid"][-5:,6:18]) < .68 or
            not supported_rise(x,y,z,lateral)):
            self.confirm = 0
            return detected
        self.confirm = min(5,self.confirm+1)
        if detected and self.confirm >= 4:
            self.approvals += 1
            return False
        return detected
