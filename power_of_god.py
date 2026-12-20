import numpy as np
import sympy as sp
import pint
import re
import uncertainties as unc
import math
import itertools
from fractions import Fraction

_UNC = re.compile(r"^\s*([-+\d.eE]+)\s*(?:\+-|\+/-|±)\s*([-+\d.eE]+)\s*(.*)$")

ureg = pint.UnitRegistry()

# ---------- symbols: name | description | SI unit ----------
_SYM = """
x|position|m
x0|initial position|m
y|height|m
y0|initial height|m
y1|height 1|m
y2|height 2|m
dx|displacement|m
v|velocity|m/s
vx|horizontal velocity|m/s
vy|vertical velocity|m/s
dv|velocity change|m/s
v0|initial velocity|m/s
v0x|initial velocity x|m/s
v0y|initial velocity y|m/s
v1|velocity 1 (initial velocity 1 in collisions)|m/s
v2|velocity 2 (initial velocity 2 in collisions)|m/s
v1x|velocity 1 x|m/s
v1y|velocity 1 y|m/s
v2x|velocity 2 x|m/s
v2y|velocity 2 y|m/s
vf1|final velocity 1 after collision|m/s
vf2|final velocity 2 after collision|m/s
vfx|final velocity x after collision|m/s
vfy|final velocity y after collision|m/s
v_avg|average velocity|m/s
vf|final velocity after collision|m/s
a|acceleration|m/s**2
g|gravitational acceleration (default 9.82)|m/s**2
gf|gravitational field strength|m/s**2
t|time|s
dt|time change|s
t0|initial time|s
Tp|period|s
r|radius|m
Rng|projectile range|m
d|distance or thickness|m
theta|angle (plain numbers = degrees)|rad
theta1|angle 1 (plain numbers = degrees)|rad
theta2|angle 2 (plain numbers = degrees)|rad
m|mass|kg
m1|mass 1|kg
m2|mass 2|kg
F|force|N
Fnet|net force|N
Fg|gravity force|N
Fn|normal force|N
Ff|friction force|N
Fc|centripetal force|N
a_c|centripetal acceleration|m/s**2
a_t|tangential acceleration|m/s**2
omega0|natural angular frequency|rad/s
mu|coefficient of friction|dimensionless
k|spring constant|N/m
K|kinetic energy|J
K0|initial kinetic energy|J
K1|kinetic energy 1|J
K2|kinetic energy 2|J
U|potential energy|J
U0|initial potential energy|J
U1|potential energy 1|J
U2|potential energy 2|J
E|total mechanical energy|J
W|work|J
P|power|W
p_mom|linear momentum|kg*m/s
J|impulse|N*s
e_rest|coefficient of restitution|dimensionless
I|moment of inertia|kg*m**2
I1|moment of inertia 1|kg*m**2
I2|moment of inertia 2|kg*m**2
Icm|moment of inertia about centre of mass|kg*m**2
tau|torque|N*m
alpha|angular acceleration|rad/s**2
omega|angular velocity|rad/s
omega1|angular velocity 1|rad/s
omega2|angular velocity 2|rad/s
Lang|angular momentum|kg*m**2/s
L|length|m
L0|initial length|m
dL|length change|m
alpha_T|linear thermal expansion coefficient|1/K
beta|volume thermal expansion coefficient|1/K
dV|volume change|m**3
Q|heat|J
Qh|heat of hot reservoir|J
Qc|heat of cold reservoir|J
c|specific heat capacity|J/(kg*K)
dT|temperature change|K
Lv|latent heat|J/kg
kc|thermal conductivity|W/(m*K)
n|amount of substance|mol
N|number of molecules|dimensionless
A|area|m**2
p|pressure|Pa
p0|initial pressure|Pa
p1|pressure of 1|Pa
p2|pressure of 2|Pa
V|volume|m**3
V0|initial volume|m**3
V1|volume of 1|m**3
V2|volume of 2|m**3
T|temperature (plain numbers = K)|K
T0|initial temperature|K
T1|temperature of 1|K
T2|temperature of 2|K
M|molar mass|kg/mol
v_rms|rms molecule speed|m/s
dof|degrees of freedom|dimensionless
gamma|adiabatic index|dimensionless
q|charge|C
q1|charge 1|C
q2|charge 2|C
E_field|electric field|N/C
sigma_q|surface charge density|C/m**2
sigma|stress|Pa
rho|density|kg/m**3
f|frequency|Hz
S|entropy|J/K
dS|entropy change|J/K
eta|efficiency|dimensionless
COP|coefficient of performance, refrigerator|dimensionless
COPh|coefficient of performance, heat pump|dimensionless
Th|hot reservoir temperature|K
Tc|cold reservoir temperature|K
Cv|molar heat capacity at constant volume|J/(mol*K)
Cp|molar heat capacity at constant pressure|J/(mol*K)
dU|internal energy change|J
h|height|m
"""

SYM = {n: (d, u) for n, d, u in (l.split("|") for l in _SYM.strip().splitlines())}
ANGLES = {"theta"}

CONST = {
    "G": 6.67430e-11,
    "R": 8.314,
    "eps0": 8.854e-12,
    "e": 1.602 * 10**-19,
    "kB": 1.381e-23,
    "NA": 6.022e23,
    "m_e": 9.11e-31,
    }
DEFAULTS = {"g": 9.82}
NS = {n: sp.Symbol(n) for n in SYM} | CONST

def _is_angle(name):
    return name.startswith("theta")

def _unit(name):
    return SYM[name][1] if name in SYM else None

def convert(value, unit_from, unit_to):
    return ureg.Quantity(value, unit_from).to(unit_to).magnitude

def _si(name, v):
    if isinstance(v, str):
        q = ureg.Quantity(v)
        return (q.to(_unit(name)) if _unit(name) else q.to_base_units()).magnitude

    return np.radians(v) if _is_angle(name) else v

def _out(name, val, to):
    if to:
        return ureg.Quantity(val, _unit(name) or "dimensionless").to(to).magnitude

    return float(np.degrees(val)) if _is_angle(name) else val

def _parse(name, v):
    """-> (SI nominal, SI error or 0)"""
    if isinstance(v, unc.core.AffineScalarFunc):
        n, s, unit = v.n, v.s, ""
    elif isinstance(v, str) and (m := _UNC.match(v)):
        n, s, unit = float(m[1]), float(m[2]), m[3].strip()
    else:
        return _si(name, v), 0
    conv = (lambda x: _si(name, f"{x} {unit}")) if unit else (lambda x: _si(name, x))
    nom = conv(n)
    return nom, abs(conv(n + s) - nom)

def _sf(v):
    """Significant figures of an input (None if not meaningful, e.g. 0)."""
    if isinstance(v, unc.core.AffineScalarFunc):
        return None
    s = (v.split()[0] if isinstance(v, str) else repr(v)).lstrip("+-")
    s = re.split(r"[eE]", s)[0]
    digits = s.replace(".", "").lstrip("0")
    if "." not in s:
        digits = digits.rstrip("0")   # trailing zeros in "100" aren't significant
    return len(digits) or None

def _round_sig(x, n):
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, n - 1 - math.floor(math.log10(abs(x))))

def _round_unc(n, s):
    """Round to 1 significant digit of the uncertainty (2 if it starts with 1)."""
    if s == 0 or not math.isfinite(s) or not math.isfinite(n):
        return unc.ufloat(n, s)
    e = math.floor(math.log10(s))
    p = -e + (1 if int(s / 10**e) == 1 else 0)
    return unc.ufloat(round(n, p), round(s, p))

FORMULAS = []

class Formula:
    def __init__(self, text, tags):
        self.text, self.tags = text, set(tags)
        lhs, rhs = text.split("=")

        self.eqs = [sp.Eq(sp.sympify(lhs, locals=NS), sp.sympify(rhs, locals=NS))]
        self.vars = {str(s) for e in self.eqs for s in e.free_symbols}

    def solve(self, unknowns, si):
        """si = dict of SI values. Returns real solutions as dicts {unknown: SI value}."""
        sub = {sp.Symbol(k): si[k] for k in self.vars - set(unknowns)}
        try:
            sols = sp.solve([e.subs(sub) for e in self.eqs], [sp.Symbol(u) for u in unknowns], dict=True)
        except NotImplementedError:
            return []
        out = []
        for s in sols:
            try:
                out.append({u: float(s[sp.Symbol(u)]) for u in unknowns})
            except (KeyError, TypeError):    # not fully solved, or complex
                pass
        return out

class System(Formula):
    """Several formulas solved together (used when no single formula is enough)."""
    def __init__(self, fs):
        self.text = "  &  ".join(f.text for f in fs)
        self.tags = set().union(*(f.tags for f in fs))
        self.eqs = [e for f in fs for e in f.eqs]
        self.vars = set().union(*(f.vars for f in fs))

def add(text, *tags):
    for f in FORMULAS:
        if f.text == text:
            f.tags |= set(tags)
            return
    FORMULAS.append(Formula(text, tags))

def _pick(cands):
    return next((c for c in cands if all(x >= 0 for x in c.values())), cands[0])

def _systems(pool, vals, target, tries=40):
    """Find 2 or 3 formulas that together determine exactly 2 or 3 unknowns. Prefers ones containing the target."""
    unk = {f: f.vars - vals.keys() for f in pool}
    cand = [f for f in pool if 2 <= len(unk[f]) <= 3]
    for must in (True, False):
        for k in (2, 3):
            for fs in itertools.combinations(cand, k):
                u = set().union(*(unk[f] for f in fs))
                if len(u) != k or (must and target not in u):
                    continue
                s = System(fs)
                if c := s.solve(sorted(u), vals):
                    return [(s, sorted(u), c)]
                tries -= 1
                if not tries:
                    return []
    return []

def _chain(target, si, pool, given=()):
    vals, steps, given = dict(si), {}, set(given)
    while target not in vals:
        best = {}                                   # per unknown: the formula that uses the most given inputs
        for f in pool:
            unk = f.vars - vals.keys()
            if len(unk) == 1 and (c := f.solve(list(unk), vals)):
                v = next(iter(unk))
                score = len(f.vars & given)
                if v not in best or score > best[v][0]:
                    best[v] = (score, f, [v], c)
        new = [b[1:] for b in best.values()]
        new = new or _systems(pool, vals, target)
        if not new:
            return None
        for f, us, c in new:                        # one round = one chain depth, so result is shortest
            st = dict(f=f, us=us, cands=c, deps=f.vars - set(us), val=_pick(c))
            vals.update(st["val"])
            steps.update({u: st for u in us})

    order = []
    def need(v):                                    # keep only steps the target depends on
        st = steps.get(v)
        if st is not None and st not in order:
            for d in st["deps"]:
                need(d)
            if st not in order:
                order.append(st)
    need(target)
    return order

def _plan(target, si, given, pool, depth=4):
    """Backward search: which formulas (or small systems) give `target`, preferring plans that use the most given inputs.
    Returns (score, chain) or None."""
    idx = {}
    for f in pool:
        for v in f.vars:
            idx.setdefault(v, []).append(f)
    avail, cache = set(si), {}

    def derive(var, d, stack):
        key = (var, d, stack)
        if key in cache:
            return cache[key]
        best = None
        if d > 0:
            opts = [((f,), (var,)) for f in idx.get(var, [])]
            for f1 in idx.get(var, []):
                for w in f1.vars - {var} - avail - stack:
                    opts += [((f1, f2), (var, w)) for f2 in idx[var] if f2 is not f1 and w in f2.vars]
            for fs, us in opts:
                others = set().union(*(f.vars for f in fs)) - set(us)
                used = {o for o in others if o in given}
                steps = []
                ok = not others & stack
                for o in others - avail if ok else ():
                    sub = derive(o, d - 1, stack | set(us))
                    if sub is None:
                        ok = False
                        break
                    steps += [x for x in sub[0] if x not in steps]
                    used |= sub[1]
                if ok:
                    steps.append((fs, us))
                    nf = sum(len(x[0]) for x in steps)
                    # top level: reward using givens, penalise extra formulas; sub-steps: simplest derivation
                    score = (2*len(used) - nf, 0) if not stack else (-nf, len(used))
                    if best is None or score > best[2]:
                        best = (steps, used, score)
        cache[key] = best
        return best

    res = derive(target, depth, frozenset())
    if res is None:
        return None
    vals, chain = dict(si), []
    for fs, us in res[0]:
        f = fs[0] if len(fs) == 1 else System(fs)
        c = f.solve(list(us), vals)
        if not c:
            return None
        st = dict(f=f, us=list(us), cands=c, deps=f.vars - set(us), val=_pick(c))
        vals.update(st["val"])
        chain.append(st)
    return res[2][0], chain

def solve(target, to=None, sig=None, eqs=None, **known):
    """solve('t', v0='88 km/h', v=0, a=-8)  ->  picks a formula and solves for t.
    Unknown/None args are ignored. `to` converts the result, e.g. to='km/h'.
    `eqs` = extra equations for this call only, e.g. eqs=['Ff = mu*m*g'].
    g defaults to 9.82 if not given.

    Chains formulas automatically if no single one is enough, and solves
    2-3 formulas together if needed (e.g. rolling: energy + v = omega*r).
    Formulas tagged 'assumption' (e.g. K = U) are only used if no chain exists without them."""

    known = {k: v for k, v in known.items() if v is not None}
    parsed = {k: _parse(k, v) for k, v in known.items()}
    si = {k: p[0] for k, p in parsed.items()}
    err = {k: p[1] for k, p in parsed.items() if p[1] > 0}
    base = {**{k: v for k, v in DEFAULTS.items() if k != target}, **si}

    custom = [Formula(t, ["custom"]) for t in eqs or []]
    plain = custom + [f for f in FORMULAS if "assumption" not in f.tags]
    p0, p1 = (_plan(target, base, set(known), pool) for pool in (plain, custom + FORMULAS))
    best = p0 if p0 and (not p1 or p1[0] <= p0[0]) else p1
    chain = best[1] if best else None
    if chain is None:                               # fallback: forward search (can also chain systems)
        for pool in (plain, custom + FORMULAS):
            chain = _chain(target, base, pool, known)
            if chain:
                break
    assumed = bool(chain) and any("assumption" in st["f"].tags for st in chain)
    if chain is None:
        print(f"No formula chain gives '{target}' from {sorted(known)}. Closest formulas:")
        find(*known)
        return

    for st in chain:
        extra = f"  (picked first of {len(st['cands'])} roots)" if len(st["cands"]) > 1 and target not in st["us"] else ""
        vs = ",  ".join(f"{u} = {st['val'][u]:.6g} {_unit(u) or ''}" for u in st["us"])
        print(f"[{st['f'].text}]  ->  {vs}{extra}")
    if assumed:
        print("note: chain uses an assumption formula (e.g. energy conservation); check it applies")
    unused = sorted(set(known) - set().union(*(st["f"].vars for st in chain)))
    if unused:
        print(f"note: unused inputs {unused}; check the chain is the one you mean")

    roots = [c[target] for c in chain[-1]["cands"]]
    if not err:
        out = [_out(target, s, to) for s in roots]
        n = sig or min([f for f in map(_sf, known.values()) if f] or [6])
        out = [_round_sig(o, n) for o in out]
        return out[0] if len(out) == 1 else out

    keys = list(err)
    args = [unc.ufloat(base[k], err[k], k) for k in keys]   # tagged, so result.error_components() shows each input's share

    def rerun(i, *xs):
        vals = {**base, **dict(zip(keys, xs))}
        for st in chain:
            c = st["f"].solve(st["us"], vals)
            if target in st["us"]:
                return c[i][target] if i < len(c) else float("nan")
            if not c:
                return float("nan")
            vals.update(_pick(c))

    out = []
    for i in range(len(roots)):
        r = unc.wrap(lambda *xs, i=i: rerun(i, *xs))(*args)
        if to is None and not _is_angle(target):
            out.append(r)                           # keeps error_components(), prints with sensible rounding
            continue
        n = _out(target, r.n, to)
        out.append(_round_unc(n, abs(_out(target, r.n + r.s, to) - n)))
    return out[0] if len(out) == 1 else out

def find(*terms, **known):
    """find('v0','a','t')  -> formulas usable with those variables (shows what they solve for)
       find('rotation')   -> keyword/tag search
       find()             -> list everything"""
    
    have = {t for t in terms if t in SYM} | set(known)
    words = [t.lower() for t in terms if t not in SYM]

    for f in FORMULAS:
        text = " ".join([f.text, *f.tags, *(SYM[v][0] for v in f.vars if v in SYM)]).lower()

        if not all(w in text for w in words):
            continue

        missing = f.vars - have

        if have and (not f.vars & have or len(missing) > 1):
            continue

        hint = f"  -> solves {missing.pop()}" if have and len(missing) == 1 else ""
        print(f"{f.text:<52} [{', '.join(sorted(f.tags))}]{hint}")

def symbols():
    for n, (d, u) in SYM.items():
        print(f"{n:<8}{d:<45}{u}")

def scales(target, *names, units=None, powers=(-2, -1, Fraction(-1, 2), 0, Fraction(1, 2), 1, 2)):
    """scales('m', 'm','v','L','g','F', units={'g': 'm/s**2'})
    target: unit string ('m' for length, 's' for time, ...). Prints primitive power-products of `names` with that dimension."""
    units = {**{n: SYM[n][1] for n in SYM}, "g": "m/s**2", **(units or {})}

    def dim(u):
        d = ureg.Quantity(1, u).dimensionality
        return np.array([float(d.get(k, 0)) for k in ("[mass]", "[length]", "[time]")])

    D = np.array([dim(units[n]) for n in names])
    goal = dim(target)

    sols = set()
    for e in itertools.product(powers, repeat=len(names)):
        if any(e) and np.allclose(np.array(e, dtype=float) @ D, goal):
            sols.add(e)

    def primitive(e):
        return not any(tuple(x / k for x in e) in sols for k in (2, 3))

    for e in sorted(filter(primitive, sols), key=lambda e: sum(map(abs, e))):
        print(" * ".join(f"{n}^{x}" if x != 1 else n for n, x in zip(names, e) if x))

# Kinematics (1D & constant acceleration)
add("v = dx / dt", "kinematics", "1D", "velocity")
add("v = v0 + a*t", "kinematics", "1D", "constant acceleration")
add("x = x0 + v0*t + a*t**2/2", "kinematics", "1D", "constant acceleration")
add("v**2 = v0**2 + 2*a*(x - x0)", "kinematics", "1D", "constant acceleration")
add("dx = x - x0", "kinematics", "1D", "displacement")
add("dv = v - v0", "kinematics", "1D", "velocity change")
add("dt = t - t0", "kinematics", "1D", "time interval")
add("dx = v*t", "kinematics", "constant velocity")
add("dx = v_avg*t", "kinematics", "average velocity")
add("a = dv/dt", "kinematics", "acceleration")
add("a = (v - v0)/dt", "kinematics", "acceleration", "constant acceleration")
add("x = x0 + v_avg*dt", "kinematics", "average velocity")
add("v_avg = (v0 + v)/2", "kinematics", "constant acceleration")
add("v = v0 + a*dt", "kinematics", "constant acceleration")
add("x = x0 + v0*dt + a*dt**2/2", "kinematics", "constant acceleration")
add("v = v1 - v2", "kinematics", "relative velocity", "1D")
add("dx = (v1 - v2)*t", "kinematics", "relative motion", "1D")

# Free fall & projectile motion
add("v = v0 + g*dt", "kinematics", "free fall", "vertical")
add("v**2 = v0**2 + 2*g*(y0 - y)", "kinematics", "free fall", "vertical")
add("v0x = v0*cos(theta)", "kinematics", "projectile", "2D")
add("v0y = v0*sin(theta)", "kinematics", "projectile", "2D")
add("v0**2 = v0x**2 + v0y**2", "kinematics", "projectile", "2D")
add("theta = atan(v0y/v0x)", "kinematics", "projectile", "2D")
add("vx = v0x", "kinematics", "projectile", "horizontal")
add("vy = v0y - g*t", "kinematics", "projectile", "vertical")
add("vy**2 = v0y**2 - 2*g*(y - y0)", "kinematics", "projectile", "vertical")
add("x = x0 + v0x*t", "kinematics", "projectile", "horizontal")
add("y = y0 + v0y*t - g*t**2/2", "kinematics", "projectile", "vertical")
add("vy = v0y + a*t", "kinematics", "vertical", "other acceleration than g")
add("vy**2 = v0y**2 + 2*a*(y - y0)", "kinematics", "vertical", "other acceleration than g")
add("y = y0 + v0y*t + a*t**2/2", "kinematics", "vertical", "other acceleration than g")
add("y = y0 + x*tan(theta) - g*x**2/(2*v0**2*cos(theta)**2)", "kinematics", "projectile", "2D", "trajectory")
add("Rng = v0**2*sin(2*theta)/g", "kinematics", "projectile", "range", "level ground")
add("Rng = 2*v0x*v0y/g", "kinematics", "projectile", "range", "level ground")

# Circular motion & angular kinematics
add("a_c = v**2/r", "circular", "centripetal acceleration")
add("a_c = omega**2*r", "circular", "centripetal acceleration")
add("v = omega*r", "circular", "tangential velocity", "rolling", "no slipping")
add("v = 2*pi*r/Tp", "circular", "period")
add("omega = 2*pi/Tp", "circular", "angular velocity", "period")
add("omega = 2*pi*f", "circular", "angular velocity", "frequency")
add("Tp = 1/f", "circular", "period", "frequency")
add("a_t = alpha*r", "circular", "tangential acceleration")
add("a_t = dv/dt", "circular", "tangential acceleration")
add("a = sqrt(a_c**2 + a_t**2)", "circular", "total acceleration")
add("Fc = m*v**2/r", "circular", "centripetal force")
add("Fc = m*omega**2*r", "circular", "centripetal force")

add("omega = omega0 + alpha*dt", "rotation", "kinematics")
add("theta = omega0*dt + alpha*dt**2/2", "rotation", "kinematics")
add("omega**2 = omega0**2 + 2*alpha*theta", "rotation", "kinematics")

# Forces, springs & inclined planes
add("Fnet = m*a", "force", "newton 2")
add("Fg = m*g", "force", "gravity")
add("Ff = mu*Fn", "force", "friction")
add("a = mu*g", "force", "friction", "flat surface", "sliding (magnitude)")
add("F = -k*(x - x0)", "force", "spring", "hooke")
add("F = -k*x", "force", "spring", "hooke")
add("Fn = m*g*cos(theta)", "force", "inclined plane", "normal")
add("Fg = m*g*sin(theta)", "force", "inclined plane", "parallel component")
add("a = g*sin(theta)", "force", "inclined plane", "frictionless")
add("a = g*(sin(theta) - mu*cos(theta))", "force", "inclined plane", "friction", "sliding down")

# Work, energy & power
add("K = m*v**2/2", "energy", "kinetic")
add("K0 = m*v0**2/2", "energy", "kinetic")
add("U = m*g*y", "energy", "gravitational potential")
add("U = k*x**2/2", "energy", "spring", "elastic potential")
add("E = K + U", "energy", "mechanical energy")
add("W = F*d*cos(theta)", "energy", "work")
add("W = K - K0", "energy", "work-energy theorem")
add("P = W/t", "energy", "power", "average")
add("P = F*v", "energy", "power", "instantaneous")
add("K1 + U1 = K2 + U2", "energy", "conservation", "mechanical")
add("v1**2/2 + g*y1 = v2**2/2 + g*y2", "energy", "conservation", "mechanical", "gravity")
add("m*v1**2/2 + m*g*y1 + W = m*v2**2/2 + m*g*y2", "energy", "conservation", "friction", "non-conservative work W")
add("m*v**2/2 = k*x**2/2 + mu*m*g*x", "energy", "spring", "friction", "block compresses spring")

# Momentum & collisions
add("p_mom = m*v", "momentum", "linear momentum")
add("J = F*dt", "momentum", "impulse")
add("J = m*dv", "momentum", "impulse")
add("m1*v1 + m2*v2 = m1*vf1 + m2*vf2", "momentum", "collision", "conservation")
add("vf = (m1*v1 + m2*v2)/(m1 + m2)", "momentum", "collision", "inelastic")
add("vf1 = ((m1 - m2)*v1 + 2*m2*v2)/(m1 + m2)", "momentum", "collision", "elastic")
add("vf2 = ((m2 - m1)*v2 + 2*m1*v1)/(m1 + m2)", "momentum", "collision", "elastic")
add("e_rest = (vf2 - vf1)/(v1 - v2)", "momentum", "collision", "restitution")
add("m1*v1x + m2*v2x = (m1 + m2)*vfx", "momentum", "collision", "inelastic", "2D")
add("m1*v1y + m2*v2y = (m1 + m2)*vfy", "momentum", "collision", "inelastic", "2D")
add("vf**2 = vfx**2 + vfy**2", "momentum", "collision", "2D")
add("theta = atan(vfy/vfx)", "momentum", "collision", "2D")
add("v1x = v1*cos(theta1)", "momentum", "components", "2D")
add("v1y = v1*sin(theta1)", "momentum", "components", "2D")
add("v2x = v2*cos(theta2)", "momentum", "components", "2D")
add("v2y = v2*sin(theta2)", "momentum", "components", "2D")
add("m1*vf1 + m2*vf2 = 0", "momentum", "explosion", "from rest")
add("U = m1*vf1**2/2 + m2*vf2**2/2", "energy", "explosion", "from rest")

# Rotation & moment of inertia
add("I = m*r**2", "rotation", "inertia", "hoop")
add("I = m*r**2/2", "rotation", "inertia", "solid cylinder", "disc")
add("I = 2*m*r**2/5", "rotation", "inertia", "solid sphere")
add("I = 2*m*r**2/3", "rotation", "inertia", "hollow sphere")
add("I = m*L**2/12", "rotation", "inertia", "rod centre")
add("I = m*L**2/3", "rotation", "inertia", "rod end")
add("I = Icm + m*d**2", "rotation", "inertia", "parallel axis")
add("tau = I*alpha", "rotation", "torque")
add("tau = r*F*sin(theta)", "rotation", "torque")
add("Lang = I*omega", "rotation", "angular momentum")
add("Lang = m*v*r", "rotation", "angular momentum", "point mass")
add("I1*omega1 = I2*omega2", "rotation", "angular momentum", "conservation")
add("K = I*omega**2/2", "rotation", "energy", "rotational kinetic")
add("a = alpha*r", "rotation", "rolling", "no slipping")
add("K = m*v**2/2 + I*omega**2/2", "rotation", "rolling", "total kinetic energy")
add("m*g*(y0 - y) = m*v**2/2 + I*omega**2/2", "rotation", "rolling", "energy", "from rest", "falling block on pulley")
add("W = m*v**2/2 + I*omega**2/2", "rotation", "rolling", "work", "from rest")
add("W = tau*theta", "rotation", "rotational work")
add("P = tau*omega", "rotation", "rotational power")
add("sigma = F/A", "strength", "stress")
add("sigma = Fc/A", "strength", "stress", "rotating mass on a string")
add("sigma = rho*r**2*omega**2", "strength", "rotation", "ring", "stress")
add("K = sigma*V/2", "strength", "rotation", "ring", "energy")

# Thermodynamics & ideal gas
add("dL = alpha_T*L0*dT", "thermo", "expansion", "linear")
add("L = L0*(1 + alpha_T*dT)", "thermo", "expansion", "linear")
add("V = V0*(1 + 3*alpha_T*dT)", "thermo", "expansion", "volume")
add("dV = beta*V0*dT", "thermo", "expansion", "volume")
add("dL = beta*L0*dT", "thermo", "expansion", "liquid column not free sideways")
add("beta = 3*alpha_T", "thermo", "expansion")
add("dT = T - T0", "thermo", "temperature change")
add("Q = m*c*dT", "thermo", "heat")
add("Q = m*Lv", "thermo", "phase change", "latent heat")
add("P = kc*A*dT/d", "thermo", "conduction")
add("p*V = n*R*T", "thermo", "ideal gas")
add("p*V = N*kB*T", "thermo", "ideal gas")
add("p1*V1/T1 = p2*V2/T2", "thermo", "ideal gas", "combined gas law")
add("p*V = p0*V0", "thermo", "ideal gas", "isothermal")
add("W = p*(V - V0)", "thermo", "ideal gas", "isobaric", "work")
add("W = (p1 + p2)*(V2 - V1)/2", "thermo", "work", "straight line in pV diagram")
add("W = n*R*T*log(V/V0)", "thermo", "ideal gas", "isothermal", "work")
add("p*V**gamma = p0*V0**gamma", "thermo", "ideal gas", "adiabatic")
add("T*V**(gamma - 1) = T0*V0**(gamma - 1)", "thermo", "ideal gas", "adiabatic")
add("gamma = Cp/Cv", "thermo", "ideal gas")
add("v_rms = sqrt(3*R*T/M)", "thermo", "ideal gas", "molecule speed")
add("v_rms = sqrt(3*kB*T/m)", "thermo", "ideal gas", "molecule speed")
add("K = 3*p*V/2", "thermo", "ideal gas", "total translational kinetic energy")
add("Cv = dof*R/2", "thermo", "ideal gas")
add("dU = n*dof/2*R*dT", "thermo", "ideal gas", "internal energy")
add("dU = Q - W", "thermo", "first law", "internal energy")
add("dU = n*Cv*dT", "thermo", "ideal gas", "internal energy")
add("Q = n*Cv*dT", "thermo", "ideal gas", "constant volume")
add("Q = n*Cp*dT", "thermo", "ideal gas", "constant pressure")
add("Cp = Cv + R", "thermo", "ideal gas", "mayer relation")
add("p = F / A", "SI")

# Entropy & heat engines
add("dS = Q/T", "thermo", "entropy", "reversible", "isothermal")
add("dS = m*c*log(T/T0)", "thermo", "entropy", "constant heat capacity")
add("dS = n*R*log(V/V0)", "thermo", "entropy", "ideal gas", "isothermal")
add("dS = n*Cv*log(T/T0) + n*R*log(V/V0)", "thermo", "entropy", "ideal gas")
add("dS = n*Cp*log(T/T0) - n*R*log(p/p0)", "thermo", "entropy", "ideal gas")
add("eta = W/Qh", "thermo", "heat engine", "efficiency")
add("eta = 1 - Tc/Th", "thermo", "carnot", "efficiency")
add("W = Qh - Qc", "thermo", "heat engine", "refrigerator", "heat pump", "work (magnitudes)")
add("Qh/Th = Qc/Tc", "thermo", "carnot", "entropy")
add("COP = Qc/W", "thermo", "refrigerator", "coefficient of performance")
add("COP = Tc/(Th - Tc)", "thermo", "refrigerator", "carnot", "coefficient of performance")
add("COPh = Qh/W", "thermo", "heat pump", "coefficient of performance")
add("COPh = Th/(Th - Tc)", "thermo", "heat pump", "carnot", "coefficient of performance")

# Gravitation & electrostatics
add("Fg = G*m1*m2/r**2", "force", "gravitation", "newton")
add("gf = G*m/r**2", "force", "gravitation", "gravitational field")
add("U = -G*m1*m2/r", "energy", "gravitation", "potential")
add("F = q1*q2/(4*pi*eps0*r**2)", "electro", "coulomb", "force")
add("U = q1*q2/(4*pi*eps0*r)", "electro", "coulomb", "potential energy")
add("E_field = q/(4*pi*eps0*r**2)", "electro", "field")
add("E_field = sigma_q/(2*eps0)", "electro", "field", "infinite plane")
add("F = q*E_field", "electro", "field", "force")

# ---------- link formulas (only used when nothing else works) ----------
add("K = U", "assumption", "energy conservation")
add("K = W", "assumption", "work-energy theorem")
add("Q = W", "assumption", "work turned into heat")
add("Fn = Fg", "assumption", "flat surface")
add("F = Fc", "assumption", "flat surface")
add("y = h", "assumption", "different heights are the same")
add("A = (d/2)**2 * pi", "assumption", "area")
add("A = V**(2/3)", "assumption", "face of a cube")