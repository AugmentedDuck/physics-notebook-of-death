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
dx|displacement|m
v|velocity|m/s
vx|horizontal velocity|m/s
vy|vertical velocity|m/s
dv|velocity change|m/s
v0|initial velocity|m/s
v0x|initial velocity x|m/s
v0y|initial velocity y|m/s
v1|velocity 1|m/s
v2|velocity 2|m/s
u1|initial velocity 1 before collision|m/s
u2|initial velocity 2 before collision|m/s
vf1|final velocity 1 after collision|m/s
vf2|final velocity 2 after collision|m/s
v_avg|average velocity|m/s
vf|final velocity after collision|m/s
a|acceleration|m/s**2
t|time|s
dt|time change|s
t0|initial time|s
Tp|period|s
r|radius|m
Rng|projectile range|m
d|distance or thickness|m
theta|angle (plain numbers = degrees)|rad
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
Icm|moment of inertia about centre of mass|kg*m**2
tau|torque|N*m
alpha|angular acceleration|rad/s**2
omega|angular velocity|rad/s
Lang|angular momentum|kg*m**2/s
L|length|m
L0|initial length|m
dL|length change|m
alpha_T|linear thermal expansion coefficient|1/K
Q|heat|J
Qh|heat of hot reservoir|J
Qc|heat of cold reservoir|J
c|specific heat capacity|J/(kg*K)
dT|temperature change|K
Lv|latent heat|J/kg
kc|thermal conductivity|W/(m*K)
n|amount of substance|mol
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
q|charge|C
q1|charge 1|C
q2|charge 2|C
E_field|electric field|N/C
rho|density|kg/m**3
f|frequency|Hz
S|entropy|J/K
dS|entropy change|J/K
eta|efficiency|dimensionless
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
    "g": 9.82,
    "G": 6.67430e-11,
    "R": 8.314, 
    "eps0": 8.854e-12, 
    "e": 1.602 * 10**-19
    }
NS = {n: sp.Symbol(n) for n in SYM} | CONST

def convert(value, unit_from, unit_to):
    return ureg.Quantity(value, unit_from).to(unit_to).magnitude

def _si(name, v):
    if isinstance(v, str):
        return ureg.Quantity(v).to(SYM[name][1]).magnitude
    
    return np.radians(v) if name in ANGLES else v

def _out(name, val, to):
    if to:
        return ureg.Quantity(val, SYM[name][1]).to(to).magnitude
    
    return float(np.degrees(val)) if name in ANGLES else val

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

        self.eq = sp.Eq(sp.sympify(lhs, locals=NS), sp.sympify(rhs, locals=NS))
        self.vars = {str(s) for s in self.eq.free_symbols}

    def solve(self, target, si):
        """si = dict of SI values. Returns list of real solutions (SI)."""
        sub = {sp.Symbol(k): si[k] for k in self.vars - {target}}
        sols = sp.solve(self.eq.subs(sub), sp.Symbol(target))
        return [float(s) for s in sols if s.is_real]

def add(text, *tags):
    FORMULAS.append(Formula(text, tags))

def _chain(target, si, allow_assumptions):
    vals, steps = dict(si), {}
    pool = [f for f in FORMULAS if allow_assumptions or "assumption" not in f.tags]
    while target not in vals:
        new = {}
        for f in pool:
            unk = f.vars - vals.keys()
            if len(unk) == 1:
                v = next(iter(unk))
                if v not in new:
                    sols = f.solve(v, vals)
                    if sols:
                        new[v] = (f, sols, f.vars - {v})
        if not new:
            return None
        for v, (f, sols, deps) in new.items():      # one round = one chain depth, so result is shortest
            vals[v] = next((s for s in sols if s >= 0), sols[0])
            steps[v] = (f, deps, sols)

    order, seen = [], set()
    def need(v):                                    # keep only steps the target depends on
        if v in steps and v not in seen:
            seen.add(v)
            for d in steps[v][1]:
                need(d)
            order.append(v)
    need(target)
    return [(v, *steps[v][::2], vals[v]) for v in order]   # (var, formula, sols, chosen value)

def solve(target, to=None, sig=None, **known):
    """solve('t', v0='88 km/h', v=0, a=-8)  ->  picks a formula and solves for t.
    Unknown/None args are ignored. `to` converts the result, e.g. to='km/h'.
    
    Chains formulas automatically if no single one is enough. Formulas tagged
    'assumption' (e.g. K = U) are only used if no chain exists without them."""

    known = {k: v for k, v in known.items() if v is not None}
    parsed = {k: _parse(k, v) for k, v in known.items()}
    si = {k: p[0] for k, p in parsed.items()}
    err = {k: p[1] for k, p in parsed.items() if p[1] > 0}

    chain = _chain(target, si, False)
    assumed = False
    if chain is None:
        chain, assumed = _chain(target, si, True), True
    if chain is None:
        print(f"No formula chain gives '{target}' from {sorted(known)}. Closest formulas:")
        find(*known)
        return

    for v, f, sols, val in chain:
        extra = f"  (picked first of {len(sols)} roots)" if len(sols) > 1 and v != target else ""
        print(f"[{f.text}]  ->  {v} = {val:.6g} {SYM[v][1]}{extra}")
    if assumed:
        print("note: chain uses an assumption formula (e.g. energy conservation); check it applies")

    sols = chain[-1][2]
    if not err:
        out = [_out(target, s, to) for s in sols]
        n = sig or min([f for f in map(_sf, known.values()) if f] or [6])
        out = [_round_sig(o, n) for o in out]
        return out[0] if len(out) == 1 else out

    keys = list(err)
    args = [unc.ufloat(si[k], err[k]) for k in keys]

    def rerun(i, *xs):
        vals = {**si, **dict(zip(keys, xs))}
        for v, f, _, _ in chain:
            s = f.solve(v, vals)
            if v == target:
                return s[i] if i < len(s) else float("nan")
            vals[v] = next((x for x in s if x >= 0), s[0])

    out = []
    for i in range(len(sols)):
        r = unc.wrap(lambda *xs, i=i: rerun(i, *xs))(*args)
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
        text = " ".join([f.text, *f.tags, *(SYM[v][0] for v in f.vars)]).lower()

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
add("vx = v0x", "kinematics", "projectile", "horizontal")
add("vy = v0y - g*t", "kinematics", "projectile", "vertical")
add("x = x0 + v0x*t", "kinematics", "projectile", "horizontal")
add("y = y0 + v0y*t - g*t**2/2", "kinematics", "projectile", "vertical")
add("y = y0 + x*tan(theta) - g*x**2/(2*v0**2*cos(theta)**2)", "kinematics", "projectile", "2D", "trajectory")
add("Rng = v0**2*sin(2*theta)/g", "kinematics", "projectile", "range", "level ground")
add("Rng = 2*v0x*v0y/g", "kinematics", "projectile", "range", "level ground")

# Circular motion & angular kinematics
add("a_c = v**2/r", "circular", "centripetal acceleration")
add("a_c = omega**2*r", "circular", "centripetal acceleration")
add("v = omega*r", "circular", "tangential velocity")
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
add("F = -k*(x - x0)", "force", "spring", "hooke")
add("F = -k*x", "force", "spring", "hooke")
add("Fn = m*g*cos(theta)", "force", "inclined plane", "normal")
add("Fg = m*g*sin(theta)", "force", "inclined plane", "parallel component")
add("a = g*sin(theta)", "force", "inclined plane", "frictionless")
add("a = g*(sin(theta) - mu*cos(theta))", "force", "inclined plane", "friction", "sliding down")

# Work, energy & power
add("K = m*v**2/2", "energy", "kinetic")
add("U = m*g*y", "energy", "gravitational potential")
add("U = k*x**2/2", "energy", "spring", "elastic potential")
add("E = K + U", "energy", "mechanical energy")
add("W = F*d*cos(theta)", "energy", "work")
add("W = K - K0", "energy", "work-energy theorem")
add("P = W/t", "energy", "power", "average")
add("P = F*v", "energy", "power", "instantaneous")
add("K1 + U1 = K2 + U2", "energy", "conservation", "mechanical")

# Momentum & collisions
add("p_mom = m*v", "momentum", "linear momentum")
add("J = F*dt", "momentum", "impulse")
add("J = m*dv", "momentum", "impulse")
add("m1*v1 + m2*v2 = m1*vf1 + m2*vf2", "momentum", "collision", "conservation")
add("vf = (m1*v1 + m2*v2)/(m1 + m2)", "momentum", "collision", "inelastic")
add("e_rest = (vf2 - vf1)/(u1 - u2)", "momentum", "collision", "restitution")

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
add("K = I*omega**2/2", "rotation", "energy", "rotational kinetic")
add("v = omega*r", "rotation", "rolling", "no slipping")
add("a = alpha*r", "rotation", "rolling", "no slipping")
add("K = m*v**2/2 + I*omega**2/2", "rotation", "rolling", "total kinetic energy")
add("W = tau*theta", "rotation", "rotational work")
add("P = tau*omega", "rotation", "rotational power")

# Thermodynamics & ideal gas
add("dL = alpha_T*L0*dT", "thermo", "expansion", "linear")
add("L = L0*(1 + alpha_T*dT)", "thermo", "expansion", "linear")
add("V = V0*(1 + 3*alpha_T*dT)", "thermo", "expansion", "volume")
add("Q = m*c*dT", "thermo", "heat")
add("Q = m*Lv", "thermo", "phase change", "latent heat")
add("P = kc*A*dT/d", "thermo", "conduction")
add("p*V = n*R*T", "thermo", "ideal gas")
add("p1*V1/T1 = p2*V2/T2", "thermo", "ideal gas", "combined gas law")
add("p*V = p0*V0", "thermo", "ideal gas", "isothermal")
add("W = p*(V - V0)", "thermo", "ideal gas", "isobaric", "work")
add("v_rms = sqrt(3*R*T/M)", "thermo", "ideal gas", "molecule speed")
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
add("dS = n*Cv*log(T/T0) + n*R*log(V/V0)", "thermo", "entropy", "ideal gas")
add("dS = n*Cp*log(T/T0) - n*R*log(p/p0)", "thermo", "entropy", "ideal gas")
add("eta = W/Qh", "thermo", "heat engine", "efficiency")
add("eta = 1 - Tc/Th", "thermo", "carnot", "efficiency")
add("W = Qh - Qc", "thermo", "heat engine", "work")
add("Qh/Th = Qc/Tc", "thermo", "carnot", "entropy")

# Gravitation & electrostatics
add("Fg = G*m1*m2/r**2", "force", "gravitation", "newton")
add("g = G*m/r**2", "force", "gravitation", "gravitational field")
add("U = -G*m1*m2/r", "energy", "gravitation", "potential")
add("F = q1*q2/(4*pi*eps0*r**2)", "electro", "coulomb", "force")
add("U = q1*q2/(4*pi*eps0*r)", "electro", "coulomb", "potential energy")
add("E_field = q/(4*pi*eps0*r**2)", "electro", "field")
add("F = q*E_field", "electro", "field", "force")

# ---------- link formulas (only used when nothing else works) ----------
add("K = U", "assumption", "energy conservation")
add("K = W", "assumption", "work-energy theorem")
add("Fn = Fg", "assumption", "flat surface")
add("y = h", "assumption", "different heights are the same")
add("A = (d/2)**2 * pi", "assumption", "area")