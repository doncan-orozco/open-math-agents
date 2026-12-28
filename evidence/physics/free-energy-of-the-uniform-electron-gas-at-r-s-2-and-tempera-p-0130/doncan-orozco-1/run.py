# SPDX-License-Identifier: Apache-2.0
"""Certified lower end for the free energy of the electron gas, r_s = 2, T = T_F.

Evaluates the right-hand side of the Theorem in README.md with outward rounding.
Trusted: IEEE-754 double +,-,*,/ (NumPy), mpmath.iv for tables, Python integers.
NumPy's exp/log/sin/cos are NOT trusted (np.log only gives a guess, which is then verified).
"""
import json
import sys
import time
from fractions import Fraction as Q

import numpy as np
from mpmath import iv

iv.dps = 40
T0 = time.time()
U = 2.0 ** -53


def need(ok, what):
    if not bool(np.all(ok)):
        raise ArithmeticError("check failed: " + what)


# ---------------------------------------------------------------- vector intervals
def up(x):
    return np.nextafter(x, np.inf)


def dn(x):
    return np.nextafter(x, -np.inf)


class V:
    """Interval [lo, hi] of double arrays; every operation rounds outward."""
    __array_priority__ = 1000

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = self.lo if hi is None else np.asarray(hi, dtype=float)

    def __add__(self, o):
        o = as_v(o)
        return V(dn(self.lo + o.lo), up(self.hi + o.hi))
    __radd__ = __add__

    def __neg__(self):
        return V(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-as_v(o))

    def __rsub__(self, o):
        return as_v(o) + (-self)

    def __mul__(self, o):
        o = as_v(o)
        p = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return V(dn(np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3]))),
                 up(np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3]))))
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = as_v(o)
        need(o.lo > 0, "division by a positive interval")
        return self * V(dn(1 / o.hi), up(1 / o.lo))

    def __rtruediv__(self, o):
        return as_v(o) / self

    def __getitem__(self, i):
        return V(self.lo[i], self.hi[i])

    def total(self):
        """Sum of all entries: |error| <= m u/(1-m u) * sum|x|, any order of summation."""
        m = self.lo.size
        need(m < 2 ** 24, "sum length")
        e = 2.0 * m * U * (np.sum(np.abs(self.lo)) + np.sum(np.abs(self.hi)))
        return V(dn(np.sum(self.lo) - up(e)), up(np.sum(self.hi) + up(e)))


def as_v(x):
    return x if isinstance(x, V) else V(x)


def from_iv(x):
    """Double interval containing an mpmath.iv number (exact comparison in rationals)."""
    out = []
    for upper in (0, 1):
        s, m, e, _ = x._mpi_[upper]
        q = Q(-int(m) if s else int(m)) * (Q(2) ** int(e))
        f = float(q)
        if upper and Q(f) < q:
            f = float(np.nextafter(f, np.inf))
        if not upper and Q(f) > q:
            f = float(np.nextafter(f, -np.inf))
        out.append(f)
    return V(out[0], out[1])


def vec_iv(xs):
    v = [from_iv(x) for x in xs]
    return V(np.array([float(a.lo) for a in v]), np.array([float(a.hi) for a in v]))


def I(q):
    q = Q(q)
    return iv.mpf(q.numerator) / q.denominator


# exp: x = i/64 + r exactly, |r| <= 1/128, table by mpmath.iv, Taylor polynomial of degree 7
_EMIN, _EMAX = -60, 8
_tab = vec_iv([iv.exp(iv.mpf(i) / 64) for i in range(_EMIN * 64, _EMAX * 64 + 1)])
_fact = [V(1.0)]
for _i in range(1, 8):
    _fact.append(_fact[-1] / float(_i))


def _exp_point(x):
    need(x <= _EMAX, "exp range")
    small = x < _EMIN
    y = np.where(small, float(_EMIN), x)
    i = np.rint(y * 64)
    r = y - i / 64                       # exact: i/64 is a double next to y
    need(np.abs(r) <= 1 / 128, "exp reduction")
    r = V(r)
    s = _fact[7]
    for k in range(6, -1, -1):
        s = s * r + _fact[k]
    s = s + V(-1e-21, 1e-21)             # (1/128)^8/8! * e^(1/128) < 4e-22
    i = i.astype(np.int64) - _EMIN * 64
    e = _tab[i] * s
    return V(np.where(small, 0.0, e.lo), e.hi)


def exp(x):
    x = as_v(x)
    return V(_exp_point(x.lo).lo, _exp_point(x.hi).hi)


def log(x):
    """Guess L = np.log, then log y = L + log(y e^-L) with |.| controlled by exp above."""
    x = as_v(x)
    need(x.lo > 0, "log of a positive number")
    a, b = np.log(x.lo), np.log(x.hi)
    ea, eb = _exp_point(a), _exp_point(b)
    need(ea.lo > 0, "log range")
    need(eb.lo > 0, "log range")
    hi = V(b) + (V(x.hi) / V(eb.lo) - 1.0)       # log t <= t - 1
    lo = V(a) - (V(ea.hi) / V(x.lo) - 1.0)
    return V(lo.lo, hi.hi)


def matvec(M, x, merr):
    """M @ x for |M| <= 1 with entrywise error merr of M; x an interval vector."""
    mid = 0.5 * (x.lo + x.hi)
    rad = up(np.maximum(up(x.hi - mid), up(mid - x.lo)))
    y = M @ mid
    m = x.lo.size
    need(m < 2 ** 16, "dot length")
    e = float(np.sum(np.abs(mid))) * (1 + 1e-9) * (merr + 2 * m * U * (1 + merr)) \
        + float(np.sum(rad)) * (1 + 1e-9) * (1 + merr)
    e = up(e * (1 + 1e-12))
    return V(dn(y - e), up(y + e))


# ---------------------------------------------------------------- parameters (exact)
MU = Q(33, 200)
R, MIX = Q(253, 200), Q(103, 200)
# per scale: delta, weight factors for the s and K forms, slope of the K factor in r^2/(1+r^2)
SCALES = [(0.961, 0.611, 0.946, -0.418), (0.830, 0.809, 0.888, 0.039),
          (0.352, 0.880, 0.876, 0.127), (0.039, 0.853, 0.743, -0.075)]
W0, PROXY = 0.01388, 0.38
NT = 512
TARGET = Q("-0.8138")
UPPER = Q("-0.5306")


def grid(spec):
    out = [Q(0)]
    for h, e in spec:
        h, e = Q(h), Q(e)
        m = (e - out[-1]) / h
        need(m.denominator == 1, "grid")
        a = out[-1]
        out += [a + h * j for j in range(1, int(m) + 1)]
    return out


ZSPEC = [("0.005", 3), ("0.01", 6), ("0.02", 10)]
QSPEC = [("0.00025", "0.5"), ("0.0005", 3), ("0.00125", 8), ("0.005", 20), ("0.05", 45)]
if len(sys.argv) > 1 and sys.argv[1] == "coarse":      # quick look only, prints no claim
    ZSPEC = [("0.02", 4), ("0.05", 10)]
    QSPEC = [("0.0025", 3), ("0.01", 10), ("0.05", 45)]
Z, QG = grid(ZSPEC), grid(QSPEC)
UNIT = Q(1, 3200000)                     # every product q*z and k*z is a multiple of this


def cube(edges):
    """(e_{j+1}^3 - e_j^3) as double intervals."""
    d = [edges[j + 1] ** 3 - edges[j] ** 3 for j in range(len(edges) - 1)]
    return vec_iv([I(x) for x in d])


zf, qf = vec_iv([I(x) for x in Z]), vec_iv([I(x) for x in QG])
zh = vec_iv([I(Z[j + 1] - Z[j]) for j in range(len(Z) - 1)])
qh = vec_iv([I(QG[j + 1] - QG[j]) for j in range(len(QG) - 1)])
z3, q3 = cube(Z), cube(QG)

pi_ = iv.pi
n_ = 3 / (32 * pi_)
T_ = (3 * pi_ ** 2 * n_) ** (iv.mpf(2) / 3) / 2
beta_ = 1 / T_
PI, N, T = from_iv(pi_), from_iv(n_), from_iv(T_)
dq3 = q3 * from_iv(1 / (6 * pi_ ** 2))

# ---------------------------------------------------------------- sin and cos of multiples of UNIT
LOW = 1 << 16
HIGH = 450 * 3200000 // LOW + 2


def _tab_sc(step, count):
    s, c = [], []
    for i in range(count):
        a = I(step * i)
        s.append(iv.sin(a))
        c.append(iv.cos(a))
    s, c = vec_iv(s), vec_iv(c)
    need(np.maximum(s.hi - s.lo, c.hi - c.lo) <= 2.3e-16, "trig table")
    return s.lo, c.lo


SA, CA = _tab_sc(UNIT, LOW)
SB, CB = _tab_sc(UNIT * LOW, HIGH)


def sincos(m):
    """Entries have absolute error at most 1.5e-15 (README, section 5)."""
    i, j = m & (LOW - 1), m >> 16
    return SA[i] * CB[j] + CA[i] * SB[j], CA[i] * CB[j] - SA[i] * SB[j]


def units(xs, scale):
    r = [x * scale for x in xs]
    need(all(x.denominator == 1 for x in r), "grid units")
    return np.array([int(x) for x in r], dtype=np.int64)


ZU, QU = units(Z, 800), units(QG, 4000)          # q z = QU*ZU*UNIT


def psi_matrix(a, b):
    """psi(x) = 3(sin x - x cos x)/x^3 at x = a_i b_j UNIT; absolute error at most 1e-13."""
    out = np.empty((len(a), len(b)))
    for lo in range(0, len(a), 512):
        m = a[lo:lo + 512, None] * b[None, :]
        x = m / 3200000.0
        s, c = sincos(m)
        big = x >= 0.5
        xb = np.where(big, x, 1.0)
        y = x * x
        ser = 1 + y * (-1 / 10 + y * (1 / 280 + y * (-1 / 15120 + y * (1 / 1330560 - y / 172972800))))
        out[lo:lo + 512] = np.where(big, 3 * (s - xb * c) / (xb * xb * xb), ser)
    return out


PSI = psi_matrix(QU, ZU)                 # rows: q nodes, columns: z nodes
PERR = 1e-13


def chi_matrix(a, b):
    """chi(x) = int_0^1 t^3 sinc(x t) dt = (2 x sin x + (2 - x^2) cos x - 2)/x^4, same error bound."""
    out = np.empty((len(a), len(b)))
    for lo in range(0, len(a), 512):
        m = a[lo:lo + 512, None] * b[None, :]
        x = m / 3200000.0
        s, c = sincos(m)
        big = x >= 0.75
        xb = np.where(big, x, 1.0)
        y = x * x
        ser = 0.0                                   # sum (-1)^m x^(2m) / ((2m+1)! (2m+4))
        for d in (1307674368000 * 18, 6227020800 * 16, 39916800 * 14, 362880 * 12, 5040 * 10, 120 * 8, 6 * 6, 4):
            ser = 1.0 / d - y * ser
        out[lo:lo + 512] = np.where(big, (2 * xb * s + (2 - xb * xb) * c - 2) / (xb * xb * xb * xb), ser)
    return out


CHI = chi_matrix(QU, ZU)

# ---------------------------------------------------------------- momentum integrals
HK = Q(1, 100)
KN = 1400                                # k up to 14
fi, gi = [], []
for j in range(KN + 1):
    k = I(HK * j)
    w = beta_ * (k * k / 2 - I(MU))
    e = iv.exp(w)
    fi.append(1 / (1 + e))
    gi.append(iv.exp(w / 2) / (1 + e))
# hypotheses of the strip bound in README section 5
need(from_iv(beta_ / 2).lo > 1.06, "strip 1")
need(from_iv(iv.exp(beta_ * (iv.mpf(1) / 8 + I(MU)))).hi < 2.0, "strip 2")
need(from_iv(beta_ / 2 * (pi_ * T_) ** 2 - beta_ * (iv.mpf(1) / 8 + I(MU))).lo > 1.5, "strip 3")
k2 = [I((HK * j) ** 2) / (2 * pi_ ** 2) for j in range(KN + 1)]
F2 = vec_iv([a * b for a, b in zip(k2, fi)])          # k^2 f/(2 pi^2)
G2 = vec_iv([a * b for a, b in zip(k2, gi)])
FF2 = vec_iv([a * b * b for a, b in zip(k2, fi)])
KK = vec_iv([I((HK * j) ** 2) for j in range(KN + 1)])
hk = from_iv(I(HK))
TINY = V(-1e-30, 1e-30)
P0 = from_iv(beta_ / 3) * hk * (KK * F2).total() + TINY
mom_f = (hk * (KK * F2).total() + TINY) / 3.0         # bounds |K''|
mom_g = (hk * (KK * G2).total() + TINY) / 3.0         # bounds |s''|, |s_h''|

mz = (np.arange(KN + 1, dtype=np.int64) * 40)[None, :] * ZU[:, None]
_s, _c = sincos(mz)
_x = np.where(mz > 0, mz / 3200000.0, 1.0)
SINC = np.where(mz > 0, _s / _x, 1.0)
SINC = np.where(_x < 0.1, 1 - _x * _x / 6 * (1 - _x * _x / 20 * (1 - _x * _x / 42 * (1 - _x * _x / 72))), SINC)
SINC[mz == 0] = 1.0
SERR = 2e-14
Kz = matvec(SINC, F2 * hk, SERR) + TINY
sz = matvec(SINC, G2 * hk, SERR) + TINY

# cutoffs d_i, Simpson sums on [d_i, 14]
CUT = [120 + 16 * i for i in range(15)]


def simpson_weights(c):
    w = np.zeros(KN + 1)
    w[c:KN + 1] = 2.0
    w[c + 1:KN:2] = 4.0
    w[c] = w[KN] = 1.0
    return V(w) * (hk / 3.0)


ezh = exp(zf * 0.5)
cut_s, rho, espec = [], [], []
for c in CUT:
    # fourth derivative by Cauchy on discs of radius 1/2; panel [k, k+2h]
    kl = np.arange(c, KN, 2) / 100.0
    g = 24 * 16 * (kl + 0.53) ** 2 / 19.7 * (1 + 1e-9)
    ga = float(np.sum(2.0 * g * exp(V(up(-0.53 * (kl - 0.5) ** 2 * (1 - 1e-9)))).hi)) * (1 + 1e-9)
    fa = float(np.sum(3.0 * g * exp(V(up(-1.06 * (kl - 0.5) ** 2 * (1 - 1e-9)))).hi)) * (1 + 1e-9)
    h5 = 1e-10 / 90 * (1 + 1e-9)
    eg, ef = up(ga * h5) + 1e-30, up(fa * h5) + 1e-30
    w = simpson_weights(c)
    e = up(ezh.hi * eg)
    cut_s.append(matvec(SINC, w * G2, SERR) + V(-e, e))
    tf = (w * F2).total() + V(-ef, ef)
    tff = (w * FF2).total() + V(-3 * ef, 3 * ef)
    d = I(HK * c)
    rho.append(from_iv(d ** 3 / (3 * pi_ ** 2)))
    espec.append(4.0 * tf - 2.0 * tff)

# decreasing slopes t_i (any choice is allowed): concave hull of a heuristic mass function
hull = [max(0.0, W0 - PROXY * float(e.hi)) for e in espec]
inds, ts, r0, m0, j0 = [], [], 0.0, 0.0, 0
while j0 < len(CUT):
    t, j = max(((hull[j] - m0) / (float(rho[j].hi) - r0), j) for j in range(j0, len(CUT)))
    if t <= 0:
        break
    inds.append(j)
    ts.append(t)
    r0, m0, j0 = float(rho[j].hi), hull[j], j + 1
ts.append(0.0)
need(all(1 > a >= b >= 0 for a, b in zip(ts, ts[1:])) and len(ts) > 1, "slopes")
tp = [[V(1.0)] for _ in ts]
for i, t in enumerate(ts):
    for p in range(10):
        tp[i].append(tp[i][-1] * t)
lam, cost, jump = V(1.0), V(0.0), []
for p in range(2, 11):
    lam = lam + tp[0][p - 1]
for i, j in enumerate(inds):
    d = V(0.0)
    for p in range(2, 11):
        dd = tp[i][p - 1] - tp[i + 1][p - 1]
        d = d + dd
        cost = cost + dd * espec[j] + (float(p - 1) / V(float(p))) * (tp[i][p] - tp[i + 1][p]) * rho[j]
    jump.append(max(0.0, float(d.lo)))
LAM = float(lam.lo)
need(LAM > 1, "lambda")


# ---------------------------------------------------------------- spatial weights, affine on cells
def cell_abs_min(f, pad):
    """Lower bounds of |f| on every cell from node enclosures and |f''| h^2/8 <= pad."""
    p0, p1 = cell_line(f, pad)
    return np.minimum(p0, p1)


def cell_line(f, pad):
    """Endpoint values (p0, p1) >= 0 of an affine minorant of |f| on every cell (0, 0 if none)."""
    pos = (f.lo[:-1] > 0) & (f.lo[1:] > 0)
    neg = (f.hi[:-1] < 0) & (f.hi[1:] < 0)
    p0 = dn(np.where(pos, f.lo[:-1], np.where(neg, -f.hi[:-1], 0.0)) - pad)
    p1 = dn(np.where(pos, f.lo[1:], np.where(neg, -f.hi[1:], 0.0)) - pad)
    ok = (p0 > 0) & (p1 > 0)
    return np.where(ok, p0, 0.0), np.where(ok, p1, 0.0)


def square_line(p0, p1, factor):
    """Affine minorant of factor*p^2 for affine p: the chord lowered by (p1-p0)^2/4."""
    d = V(p1) - p0
    d = d * d * 0.25
    a0, a1 = ((V(p0) * p0 - d) * factor).lo, ((V(p1) * p1 - d) * factor).lo
    ok = (a0 > 0) & (a1 > 0)
    return np.where(ok, a0, 0.0), np.where(ok, a1, 0.0)


zl, zr = zf[slice(None, -1)], zf[slice(1, None)]
z4 = vec_iv([I(Z[j + 1] ** 4 - Z[j] ** 4) for j in range(len(Z) - 1)])
z5 = vec_iv([I(Z[j + 1] ** 5 - Z[j] ** 5) for j in range(len(Z) - 1)])
z6 = vec_iv([I(Z[j + 1] ** 6 - Z[j] ** 6) for j in range(len(Z) - 1)])
fpi = from_iv(4 * pi_)


def coeffs(line):
    """alpha, beta of the affine function alpha + beta r with the given endpoint values."""
    a0, a1 = as_v(line[0]), as_v(line[1])
    return (a0 * zr - a1 * zl) / zh, (a1 - a0) / zh


def mass(line):
    al, be = coeffs(line)
    return fpi * (al * z3 / 3.0 + be * z4 / 4.0)


zpad = (zh * zh * 0.125)
ps, pk = (zpad * mom_g).hi, (zpad * mom_f).hi
cap = square_line(*cell_line(sz, ps), LAM)
cr0, cr1 = V(np.zeros(len(Z) - 1)), V(np.zeros(len(Z) - 1))
for j, d in zip(inds, jump):
    m0_, m1_ = square_line(*cell_line(cut_s[j], ps), d)
    cr0, cr1 = cr0 + m0_, cr1 + m1_
WL = (np.minimum(cap[0], np.maximum(cr0.lo, 0.0)), np.minimum(cap[1], np.maximum(cr1.lo, 0.0)))
AS = tuple(np.maximum(0.0, (V(c) - w).lo) for c, w in zip(cap, WL))
AK = square_line(*cell_line(Kz, pk), LAM)
AK = tuple(np.where(zf.hi[1:] <= 0.0501, 0.0, x) for x in AK)
AS, AK = [tuple(np.where(np.minimum(A[0], A[1]) > 0, x, 0.0) for x in A) for A in (AS, AK)]
credit = mass(WL).total() * 4.0
const = cost - credit
print("lambda %.6f  constant %.8f  (%.1fs)" % (LAM, float(const.hi), time.time() - T0), flush=True)

# ---------------------------------------------------------------- charge profile
m2 = R ** 2 * (3 * (1 - MIX) / 5 + 5 * MIX / 7)
J0 = (1 + (1 - MIX) ** 2 / 5 + 2 * MIX * (1 - MIX) / 7 + MIX ** 2 / 9) / R
ER = from_iv(-I(J0) / 2 - 2 * pi_ * n_ * I(m2) / 3)


def form(x):
    if x == 0:
        return iv.mpf(1)
    x = I(x)
    s, c = iv.sin(x), iv.cos(x)
    j3 = 3 * (s - x * c) / x ** 3
    j5 = 5 * ((3 * x ** 2 - 6) * s + (6 * x - x ** 3) * c) / x ** 5
    return I(1 - MIX) * j3 + I(MIX) * j5


iv.dps = 50
ff = vec_iv([form(R * q) for q in QG])
iv.dps = 40
jm = cell_abs_min(ff, (qh * qh * from_iv(I(m2) / 24)).hi)
UR = np.maximum(0.0, (V(jm) * jm * from_iv(2 * pi_ * beta_) / (qf[1:] * qf[1:])).lo)


# ---------------------------------------------------------------- transforms of piecewise affine and step functions
def jumps(c):
    """left value minus right value at every edge, zero outside."""
    lo = np.concatenate([[0.0], c.lo]), np.concatenate([c.lo, [0.0]])
    hi = np.concatenate([[0.0], c.hi]), np.concatenate([c.hi, [0.0]])
    return V(lo[0], hi[0]) - V(lo[1], hi[1])


def line_transform(line):
    """hat a at the q nodes for a piecewise affine radial weight a (README, section 5)."""
    al, be = coeffs(line)
    return matvec(PSI, jumps(al) * Z3 * fpt, PERR) + matvec(CHI, jumps(be) * Z4 * fpi, PERR)


Z3 = vec_iv([I(x ** 3) for x in Z])
Z4 = vec_iv([I(x ** 4) for x in Z])
Q3 = vec_iv([I(x ** 3) for x in QG])
Q5 = vec_iv([I(QG[j + 1] ** 5 - QG[j] ** 5) for j in range(len(QG) - 1)])
fpt, ips = from_iv(4 * pi_ / 3), from_iv(1 / (6 * pi_ ** 2))
# barycentre of each q cell for the measure q^2 dq
bary = vec_iv([I((Q(3, 4) * (b ** 4 - a ** 4) / (b ** 3 - a ** 3) - a) / (b - a)) for a, b in zip(QG, QG[1:])])


def weight_ranges(coef):
    """hat a(0); pointwise range and range of the q^2 dq mean of hat a on every q cell."""
    F = line_transform(coef)
    a0 = mass(coef).total()
    al, be = coeffs(coef)
    curv = (al * z5 / 5.0 + be * z6 / 6.0).total() * fpt          # (1/3) int z^2 a d^3z
    pad = (qh * qh * 0.125 * curv).hi
    lo = dn(np.minimum(F.lo[:-1], F.lo[1:]) - pad)
    hi = up(np.maximum(F.hi[:-1], F.hi[1:]) + pad)
    mean = F[slice(None, -1)] * (1.0 - bary) + F[slice(1, None)] * bary + V(-pad, pad)
    return a0, V(lo, hi), mean


def quad_forms(bs, bK):
    s0, S, Sm = weight_ranges(bs)
    k0, K, Km = weight_ranges(bK)
    out = []
    for sg in (1.0, -1.0):
        B = (s0 + S * sg + k0 - K) * 2.0
        Bm = (s0 + Sm * sg + k0 - Km) * 2.0
        lo = np.maximum(0.0, np.maximum(B.lo, Bm.lo))
        out.append((lo, np.maximum(B.hi, lo)))          # (lower bound of the mean, pointwise upper bound)
    return out


def variances(Cp, Cm):
    tot = V(Cp) + Cm
    c0 = (tot * dq3).total()
    curv = (tot * Q5).total() * from_iv(1 / (30 * pi_ ** 2))        # (1/3) int_q q^2 C
    pad = (zpad * curv).hi
    res = []
    for coef, sg in ((V(Cp) - Cm, 1.0), (tot, -1.0)):
        F = matvec(PSI.T, jumps(coef) * Q3 * ips, PERR) * sg
        lo = np.minimum(F.lo[:-1], F.lo[1:])
        hi = np.maximum(F.hi[:-1], F.hi[1:])
        node = c0 + F
        res.append((np.maximum(0.0, dn(dn(c0.lo + lo) - pad)), up(up(c0.hi + hi) + pad), node, pad))
    return res


# ---------------------------------------------------------------- angular functions
H = NT // 2
PM = 256                                                   # modes kept
_cs = vec_iv([iv.cos(2 * pi_ * j / NT) for j in range(NT)])
need(_cs.hi - _cs.lo <= 2.3e-16, "angular table")
COS = _cs.lo[np.outer(np.arange(H + 1), np.arange(H + 1)) % NT]      # error <= 2.3e-16
jw = np.ones(H + 1)
jw[1:H] = 2.0
SINC2 = vec_iv([iv.mpf(1)] + [(iv.sin(pi_ * p / NT) / (pi_ * p / NT)) ** 2 for p in range(1, PM + 1)])
P2 = np.arange(PM + 1, dtype=float) ** 2
FOLD = np.zeros((PM + 1, H + 1))
for p in range(PM + 1):
    r = p % NT
    FOLD[p, min(r, NT - r)] += 1.0 if p == 0 else 2.0
LIFT = from_iv((2 * pi_ / NT) ** 2 / 8)
TNODE = vec_iv([1 - iv.cos(2 * pi_ * j / NT) for j in range(H + 1)])


def smooth_log(E, s):
    """Upper bound of log of the average of the piecewise linear interpolant of the node
    values E >= 0 under a Gaussian shift of variance s (a thin interval)."""
    G = exp(V(-1.0) * V(P2)[None, :] * V(s.lo[:, None], s.hi[:, None]) * 0.5) * SINC2[None, :]
    mid, rad = 0.5 * (G.lo + G.hi), up(G.hi - G.lo)
    Gf = mid @ FOLD
    Eh = (E * jw) @ COS.T / NT                             # Fourier coefficients of the node values
    val = (Gf * Eh) @ COS
    emax = np.max(E, axis=1)
    gsum = np.sum(mid, axis=1) * 2.01 + 1.0
    # rounding: at most 600 operations, each with relative error 2.3e-16, on terms bounded by gsum*emax
    err = emax * (gsum * 4e-13 + 2.01 * np.sum(rad, axis=1))
    x = PM * s.lo
    need(x * PM > 80, "mode cutoff")
    tail = 1e-15 * emax                                     # README section 5
    y = up(val + up(err + tail)[:, None])
    need(y > 0, "positive average")
    return log(V(y)).hi


def curvature(P):
    h = 2 * np.pi / NT
    return np.maximum(0.0, (49 / 18 * P[:, 0] - 2 * (1.5 * P[:, 1] - 0.15 * P[:, 2] + P[:, 3] / 90)) / h ** 2)


zc = 0.5 * (zf.lo[1:] + zf.lo[:-1])
tt = zc ** 2 / (1 + zc ** 2)
LINES = (AS, AK)
ON = [np.minimum(A[0], A[1]) > 0 for A in LINES]
MASS = [mass(A) for A in LINES]
# cell mean of (r - r_j)/h for the measure a(r) r^2 dr
BARY = []
for A, on, m in zip(LINES, ON, MASS):
    al, be = coeffs(A)
    x = fpi * (al * z4 / 4.0 + be * z5 / 5.0)
    d = V(np.where(on, m.lo, 1.0), np.where(on, m.hi, 1.0))
    x = (x / d - zl) / zh
    BARY.append(V(np.clip(x.lo, 0.0, 1.0), np.clip(x.hi, 0.0, 1.0)))
# On a cell every function is a(z) times (kappa + phi(t)); phi is stored at the angular nodes,
# the cell means of kappa are summed into "spatial" at once.
PHI = [np.repeat((-TNODE).hi[None, :], len(zc), axis=0) for _ in LINES]
spatial = V(0.0)
det = V(0.0)
spent = [V(np.zeros(len(UR))), V(np.zeros(len(UR)))]
for level, (delta, es, ek, sl) in enumerate(SCALES):
    need(0 < delta < 1, "delta")
    om = V(1.0) - delta
    ratio = [es * curvature(PHI[0]), np.maximum(ek * (1 + sl * tt), 0.0) * curvature(PHI[1])]
    ratio = [np.where(on & (x > 1e-9), x, 0.0) for on, x in zip(ON, ratio)]
    # the weight b = ratio * a is affine on the cells; its endpoint values are enclosed
    B = quad_forms(*[(V(x) * A[0], V(x) * A[1]) for x, A in zip(ratio, LINES)])
    C = []
    for i in range(2):
        left = np.maximum(0.0, UR * (1 - 1e-11) - spent[i].hi)      # aims below the budget
        blo, bhi = B[i]
        c = np.minimum(left / (1 + left * bhi), (1 - delta) / np.maximum(bhi, 1e-300)) * (1 - 1e-12)
        c = np.where(left > 1e-9 * UR, c, 0.0)
        cb = V(c) * bhi
        need(cb.hi <= om.lo, "covariance condition 1")
        new = spent[i] + V(c) / (1.0 - cb)
        spent[i] = V(np.where(c > 0, new.lo, spent[i].lo), np.where(c > 0, new.hi, spent[i].hi))
        # Jensen: mean of log(1 - C B) <= log(1 - C mean B)
        det = det + (dq3 * log(1.0 - V(c) * blo)).total() * 0.5
        C.append(c)
    var = variances(*C)
    half = log(V(delta)).lo * -0.5
    for i in range(2):
        l, u, node, pad = var[i]
        vm = node[slice(None, -1)] * (1.0 - BARY[i]) + node[slice(1, None)] * BARY[i] + V(-pad, pad)
        vlo, vhi = np.clip(vm.lo, l, u), np.clip(vm.hi, l, u)      # cell mean of the variance
        P = PHI[i]
        on = ratio[i] > 0
        ki = V(ratio[i]) / om                                       # 1/k
        top = np.max(P, axis=1)
        # default: drop the angle, phi <= max phi, and keep only the normalisation
        kap = np.where(on, up(top + (ki * V(vhi) * half).hi), top)
        new = np.zeros_like(P)
        full = np.nonzero(on & (l > 0.0045) & (u > l))[0]
        if full.size:
            ends = []
            kf = ki[full]
            for v in (l[full], u[full]):
                e = V(P[full]) * (V(1.0) / (kf * v))[:, None]
                mx = np.max(e.hi, axis=1)
                E = np.maximum(exp(V(up(e.hi - mx[:, None]))).hi, 0.0)
                lg = smooth_log(E, V(v) / delta)
                ends.append(((V(lg) + mx[:, None] + half) * (kf * v)[:, None]).hi)
            gap = V(u[full]) - l[full]
            chord = (gap * gap / (V(l[full]) * 16.0) * kf).hi
            s0, s1 = ends[0][:, 0], ends[1][:, 0]
            worst = np.where(s1 >= s0, vhi[full], vlo[full])
            lamb = (V(worst) - l[full]) / gap
            kap[full] = up((V(s0) * (1.0 - lamb) + V(s1) * lamb).hi + chord)
            new[full] = np.maximum(up(ends[0] - s0[:, None]), up(ends[1] - s1[:, None]))
        PHI[i] = new
        mm = MASS[i]
        spatial = spatial + (V(np.maximum(mm.lo, 0.0), np.where(ON[i], mm.hi, 0.0)) * V(kap)).total() * 2.0
    print("scale %d  det %.8f  spatial %.8f  v_s(0) %.4f  (%.1fs)" % (
        level + 1, float(det.hi), float(spatial.hi), var[0][1][0], time.time() - T0), flush=True)
for i in range(2):
    need(spent[i].hi <= UR, "covariance condition 2")

L = float(len(SCALES) + 1)          # one interpolation step per scale and one for the final maximum
for P, mm, on in zip(PHI, MASS, ON):
    top = V(np.max(P, axis=1)) + LIFT * L
    spatial = spatial + (V(np.maximum(mm.lo, 0.0), np.where(on, mm.hi, 0.0)) * V(top.hi)).total() * 2.0
w = const + det + spatial
low = ER + from_iv(I(MU)) - (T / N) * (P0 * 2.0 + w)
print("E_R %.8f  ideal %.8f  determinant %.8f  spatial %.8f" % (
    float(ER.lo), float((from_iv(I(MU)) - T / N * P0 * 2.0).lo), float(det.hi), float(spatial.hi)))
print("certified lower bound %.10f  width of last interval %.1e  (%.1fs)" % (
    float(low.lo), float(low.hi - low.lo), time.time() - T0), flush=True)
if len(sys.argv) == 1:
    need(Q(float(low.lo)) >= TARGET, "target")
    print(json.dumps({"interval": [str(TARGET.numerator) + "/" + str(TARGET.denominator),
                                   str(UPPER.numerator) + "/" + str(UPPER.denominator)]}))
