"""Causal correction for visually confirmed climbing on the Go1 rough gait."""
import numpy as np


SIDE = np.array([-1., 1., -1., 1.], np.float32)
FORE = np.array([1., 1., -1., -1.], np.float32)


class GradeFeedback:
    """Read only the original 48 inputs. Preserve the caller's PD and joint limits."""
    def __init__(self, base, coeff, riser=(), hold=0.):
        self.base = base
        self.spec = base.spec
        self.gain = np.asarray(coeff if len(coeff) else [0.]*9, float)
        self.riser = np.asarray(riser if len(riser) else [0.]*9, float)
        for coeffs in (self.gain,self.riser):
            if (coeffs.shape != (9,) or not np.isfinite(coeffs).all()
                    or np.any(np.abs(coeffs) > 1.0000001)):
                raise ValueError("Expected nine bounded slope gains")
        self.active = False
        self.holding = False
        self.hold_gain = hold
        self.still = 0
        self.braced = None
        self.velocity = np.zeros(2)
        self.buffer = 0.

    def action(self, observation):
        x = observation
        if self.holding and not np.any(x[45:48]) and self.hold_gain:
            return self.stand(x)
        self.still = 0
        self.braced = None
        if not self.active or x[45] <= .05:
            self.velocity[:] = x[:2]
            self.buffer = 0.
            return self.base.action(x)
        self.velocity += .24*(x[:2]-self.velocity)
        pitch_up = -float(x[6]) - .04*float(x[4])
        roll = -float(x[7]) + .05*float(x[3])
        # Fast engagement on pitching up, conservative decay on the crest.
        alpha = np.clip((pitch_up-.022)/.083, 0., 1.)
        self.buffer = alpha = max(.88*self.buffer, float(alpha))
        if alpha <= 1.e-4:
            return self.base.action(x)
        g = (self.riser if self.active=="curb" else self.gain)*alpha
        reference = x.copy()
        lag = np.clip(x[45]-self.velocity[0], 0., .38)
        reference[45] = np.clip(x[45]+.48*g[0]*lag, .23, .85)
        reference[46] = np.clip(1.3*g[1]*roll+g[2]*self.velocity[1], -.16, .16)
        act = self.base.action(reference)
        # Shift weight with a symmetric stance and a small differential leg
        # extension. Corrections are normalized joint targets, not torques.
        sag = 1.55*g[3]*pitch_up
        lat = 2.1*g[4]*roll
        extension = np.clip(FORE*sag + SIDE*lat + .12*g[5], -.205, .205)
        act[0::3] += np.clip(.15*g[6]*SIDE + .95*g[7]*roll, -.15, .15)
        act[1::3] += .43*extension + .090*g[8]
        act[2::3] -= extension
        return act

    def stand(self, x):
        """Settle using the normal zero command before holding a damped stance."""
        action = self.base.action(x)
        self.still += 1
        if self.still < 18:
            self.braced = action.copy() if self.braced is None else .8*self.braced+.2*action
            return action
        gain = min(1.,(self.still-17)/23.)
        gain = gain*gain*(3.-2.*gain)
        lean = -x[6]-.057*x[4]
        roll = -x[7]+.057*x[3]
        correction = np.clip(-self.hold_gain*(FORE*lean+SIDE*roll),-.13,.13)
        level = np.stack([-.028*SIDE, .042-correction, .33+2*correction],axis=1).ravel()
        target = .45*self.braced + .55*level
        return np.clip(action+gain*(target-action),-1.,1.)
