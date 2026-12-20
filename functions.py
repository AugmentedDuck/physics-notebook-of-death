import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit
import uncertainties as unc

# =================================
#
#   CONSTANTS
# 
# =================================

g = 9.81
pi = sp.pi
gas_constant = 8.314
boltzmann = 1.381 * 10**-23
Avogadros_number = 6.022 * 10**23
stefan_boltzmann = 5.67 * 10 **-8
elementary_charge = 1.602 * 10**-19
vacuum_permittivity = 8.854 * 10**-12
vacuum_permeability = 1.257 * 10**-6
coulomb_constant = 8.998 * 10**9
speed_of_light = 2.998 * 10**8
electron_mass = 9.11 * 10**-31

thermal_expasion_alpha_dict =  {
    "aluminum": 25 * 10**-6,
    "brass"   : 19 * 10**-6,
    "copper"  : 17 * 10**-6,
    "gold"    : 14 * 10**-6,
    "iron"    : 12 * 10**-6,
    "steel"   : 12 * 10**-6,
    "invar"   : 0.9 * 10**-6,
    "silver"  : 18 * 10**-6,
    "lead"    : 29 * 10**-6,
    "glass"   : 9 * 10**-6,
    "pyrex"   : 3 * 10**-6,
    "quartz"  : 0.4 * 10**-6,
    "concrete": 12 * 10**-6,
    "brick"   : 12 * 10**-6,
    "marble"  : 2.5 * 10**-6,
}

thermal_expasion_beta_dict =  {
    "ether"        : 1650 * 10**-6,
    "ethyl alcohol": 1100 * 10**-6,
    "gasoline"     : 950 * 10**-6,
    "glycerin"     : 500 * 10**-6,
    "mercury"      : 180 * 10**-6,
    "water"        : 210 * 10**-6,
    "air"          : 3400 * 10**-6,
    "gases"        : 3400 * 10**-6,
}

specific_heat_dict = {
    "aluminum": 900,
    "asbestos": 800,
    "concrete": 840,
    "granite" : 840,
    "copper"  : 387,
    "glass"   : 840,
    "gold"    : 129,
    "human"   : 3500,
    "ice"     : 2090,
    "iron"    : 452,
    "steel"   : 452,
    "lead"    : 128,
    "silver"  : 235,
    "wood"    : 1700,
    "benzene" : 1740,
    "ethanol" : 2450,
    "glycerin": 2410,
    "mercury" : 139,
    "water"   : 4186,
    "air"     : 721,
    "ammonia" : 1670,
    "CO2"     : 638,
    "nitrogen": 739,
    "oxygen"  : 651,
    "steam"   : 1520,
}

specific_melt_dict = {
    "helium"  : 5.23,
    "hydrogen": 58.6,
    "nitrogen": 25.5,
    "oxygen"  : 13.8,
    "ethanol" : 104,
    "ammonia" : 332,
    "mercury" : 11.8,
    "water"   : 334,
    "sulfur"  : 38.1,
    "lead"    : 24.5,
    "antimony": 165,
    "aluminum": 380,
    "silver"  : 88.3,
    "gold"    : 64.5,
    "copper"  : 134,
    "uranium" : 84,
    "tungsten": 184,
}

specific_vapor_dict = {
    "helium"  : 20.9,
    "hydrogen": 452,
    "nitrogen": 201,
    "oxygen"  : 213,
    "ethanol" : 854,
    "ammonia" : 1370,
    "mercury" : 272,
    "water"   : 2256,
    "sulfur"  : 326,
    "lead"    : 871,
    "antimony": 561,
    "aluminum": 11400,
    "silver"  : 2336,
    "gold"    : 1578,
    "copper"  : 5069,
    "uranium" : 1900,
    "tungsten": 4810,
}

thermal_conductivity_dict = {
    "diamond"     : 2000,
    "silver"      : 420,
    "copper"      : 390,
    "gold"        : 318,
    "aluminum"    : 220,
    "steel"       : 80,
    "iron"        : 80,
    "stainless"   : 14,
    "ice"         : 2.2,
    "glass"       : 0.84,
    "concrete"    : 0.84,
    "brick"       : 0.84,
    "water"       : 0.6,
    "fatty tissue": 0.2,
    "asbestos"    : 0.16,
    "plasterboard": 0.16,
    "wood-low"    : 0.08,
    "wood-high"   : 0.16,
    "snow"        : 0.1,
    "cork"        : 0.042,
    "glass wool"  : 0.042,
    "wool"        : 0.04,
    "polystyrene" : 0.035,
    "down feather": 0.025,
    "air"         : 0.023,
}


# =================================
#
#   UNIT CONVERSION
#
# =================================

def kmt_to_ms(speed_kmt: float):
    return speed_kmt / 3.6

def ms_to_kmt(speed_mp: float):
    return speed_mp * 3.6

def days_to_seconds(days: float):
    return days * 24 * 3600

def hours_to_seconds(hours: float):
    return hours * 3600

def degree_to_radians(angle_deg: float):
    return angle_deg * pi / 180

def radian_to_degree(angle_rad: float):
    return angle_rad * 180 / pi

def rpm_to_radians_p_per_s(rpm):
    return 2 * pi * rpm / 60

def celsius_to_kelvin(celsius):
    return celsius + 273.15

def kelvin_to_celsius(kelvin):
    return kelvin - 273.15

# =================================
#
#   BASIC KINEMATICS
#
# =================================

def velocity_from_v0_a_t(initialVelocity, acceleration, time):
    '''
    v = v0 + at
    '''
    return initialVelocity + acceleration * time

def acceleration_from_v0_v_t(initialVelocity, velocity, time):
    '''
    (v - v0) / t = a
    '''
    return (velocity - initialVelocity) / time

def position_from_x0_v0_a_t(initialPosition, initialVelocity, acceleration, time):
    '''
    x = x0 + v0 t + 1/2 a t^2
    '''
    return initialPosition + initialVelocity * time + sp.Rational(1,2) * acceleration * time**2

def velocity_from_x0_x_v0_a(initialVelocity, acceleration, position, initialPosition):
    '''
    v = sqrt(v0^2 + 2a(x - x0))
    '''
    velocitySquared = initialVelocity**2 + 2*acceleration*(position-initialPosition)
    return sp.sqrt(velocitySquared)

def position_from_x0_v0_v_a(velocity, initialVelocity, acceleration,initialPosition):
    '''
    x = (v^2 - v0^2) / 2a + x0
    '''
    return (velocity**2-initialVelocity**2) / (2*acceleration) + initialPosition

def time_from_v0_v_a(velocity, initialVelocity, acceleration):
    '''
    t = (v - v0) / a
    '''
    return (velocity - initialVelocity) / acceleration

def time_from_x0_x_v0_a(position, initialPosition, initialVelocity, acceleration):
    '''
    x = x0 + v0 t + 1/2 a t^2

    Solve for t, returns both solutions
    '''
    t = sp.symbols("t")

    equation = sp.Eq(position, initialPosition + initialVelocity*t + sp.Rational(1,2)*acceleration*t**2)

    return sp.solve(equation, t)

def velocity_from_x0_x_a_t(position, initialPosition, time, acceleration):
    '''
    v = (x - x0 - 1/2*a*t^2) / t
    '''
    return (position - initialPosition - 1/2*acceleration*time**2) / time

# =================================
#
#   Geometry / Vectors / Trig
#
# =================================

def vector_magnitude(x, y, z = 0):
    '''
    aka Norm or Lenght
    '''
    return sp.sqrt(x**2 + y**2 + z**2)

def relative_speed(velocity_x1, velocity_y1, velocity_x2, velocity_y2):
    x = velocity_x1 - velocity_x2
    y = velocity_y1 - velocity_y2
    return vector_magnitude(x,y)

def adjacent_from_angle_opposite(theta, opposite):
    '''
    b^2 = c^2 - a^2

    c = a / sin(theta) 
    '''
    hypotenuse = opposite / sp.sin(degree_to_radians(theta))
    return sp.sqrt(hypotenuse**2 - opposite**2)

def adjacent_from_angle_hypotenuse(theta, hypotenuse):
    '''
    b = c * cos(theta)
    '''
    theta2 = degree_to_radians(theta)

    return hypotenuse * sp.cos(theta2)

def opposite_from_angle_hypotenuse(theta, hypotenuse):
    '''
    b = c * sin(theta)
    '''
    theta2 = degree_to_radians(theta)

    return hypotenuse * sp.sin(theta2)

def angle_from_opposite_adjecent(adjecent, opposite):
    '''
    theta_A = atan(a / b)
    '''

    theta = sp.atan(opposite / adjecent)
    return radian_to_degree(theta)

# =================================
#
#   CIRCULAR MOTION
#
# =================================

def centripetal_acceleration_from_v_r(velocity, radius):
    '''
    a = v^2 / r
    '''
    return velocity**2 / radius

def centripetal_acceleration_from_ta_t_r(radius, tangentialAcceleratoin, time):
    '''
    ca = (ta^2 * t^2) / r
    '''
    return (tangentialAcceleratoin**2 * time**2) / radius

def velocity_from_r_p(radius, period):
    '''
    v = 2*pi*r / p
    '''
    return (2 * radius * pi) / period

def period_from_ca_r(acceleration, radius):
    '''
    p = 2*pi*sqrt(r / ca)
    '''
    return 2 * pi * sp.sqrt(radius / acceleration)

# =================================
#
#   PROJECTILE MOTION
#
# =================================

def distance_from_v0_a_angle(intialVelocity, theta, gravity = g):
    '''
    x = (v0^2 * sin(2*theta)) / g
    '''
    return (intialVelocity**2 * sp.sin(degree_to_radians(2*theta))) / gravity

def velocity_from_x_y_angle(theta, x, y, gravity = g):
    '''
    v = 1 / cos(theta) * sqrt((g * x^2) / (2(tan(theta)*x - y)))
    '''
    theta2 = degree_to_radians(theta)

    numerator = gravity * x**2
    denominator = 2 * (sp.tan(theta2) * x - y) * sp.cos(theta2)**2

    return sp.sqrt(numerator / denominator)

# =================================
#
#   TRAVEL / MOTION
#
# =================================

def distance_from_v_t(velocity, time):
    '''
    x = v t
    '''
    return velocity * time

def time_from_v_dx(speed, length):
    '''
    t = dx / v
    '''
    return length / speed

def minimum_travel_time_from_dx_mv_a_ba(acceleration, braking, distance, maxSpeed):
    '''
    Assumes:
    - Start at rest
    - End at rest
    - Reaches max speed
    '''

    cruiseTime = distance / maxSpeed
    accelerationTime = maxSpeed / (2 * acceleration)
    brakingTime = maxSpeed / (2 * braking)

    return cruiseTime + accelerationTime + brakingTime

# =================================
#
#   FORCES
#
# =================================

def acceleration_from_m_f(mass, force):
    '''
    a = F / m
    '''
    return force / mass

def mass_from_a_f(acceleration, force):
    '''
    m = F / a
    '''
    return force / acceleration

def force_from_a_m(acceleration, mass):
    '''
    F = m * a
    '''
    return acceleration * mass

def force_of_gravity(mass, gravity = g):
    '''
    F = m * g
    '''
    return mass * gravity

def friction_force_from_fn_cof(normal_force, coefficient_of_friction):
    '''
    Ff = FN * CoF
    '''

    return normal_force * coefficient_of_friction

def coefficient_of_friction_from_fn_ff(normal, friction_force):
    '''
    CoF = Ff / FN
    '''
    return friction_force / normal

def minimum_angle_from_cof(coefficient_of_friction):
    '''
    theta = atan(CoF)
    '''

    return radian_to_degree(sp.atan(coefficient_of_friction))

def hookes_law_from_x0_x_k(initial_position, position, k):
    '''
    F = -k * (x - x0)
    '''
    return -k * (position - initial_position)

def hookes_law_from_x_f_k(position, force, k):
    '''
    x0 = F / k + x
    '''
    return force / k + position

def hookes_law_from_x0_f_k(inital_position, force, k):
    '''
    x = x0 - F / k
    '''
    return inital_position - force / k

def hookes_law_from_x0_x_f(initial_position, position, force):
    '''
    k = -F / (x - x0)
    '''

    return -force / (position - initial_position)

# =================================
#
# ENERGY AND WORK
#
# =================================

def kinetic_from_v_m(velocity, mass):
    '''
    K = 1/2 * m * v^2
    '''
    return sp.Rational(1,2) * mass * velocity**2

def mass_from_v_ke(velocity, kinetic_energy):
    '''
    m = 2K/v^2
    '''
    return (2 * kinetic_energy) / velocity**2

def velocity_from_m_ke(mass, kinetic_energy):
    '''
    v = sqrt(2K/m)
    '''
    velocity_squared = (2 * kinetic_energy) / mass
    return sp.sqrt(velocity_squared)

def potential_from_h_m(height, mass, gravity = g):
    '''
    W = hmg
    '''
    return height * mass * gravity

def height_from_m_pe(mass, potential_energy, gravity = g):
    '''
    h = W / mg
    '''
    return potential_energy / (mass * gravity)

def mass_from_h_pe(height, potential_energy, gravity = g):
    '''
    m = W / hg
    '''
    return potential_energy / (height * gravity)

def work_from_dx_theta_f(distance, force, theta = 0):
    '''
    W = F * s * cos(theta)
    '''

    return force * distance * sp.cos(degree_to_radians(theta))

def distance_from_theta_f_w(force, work, theta = 0):
    '''
    s = W / (F * cos(theta))
    '''

    return work / (force * sp.cos(degree_to_radians(theta)))

def force_from_dx_theta_w(distance, work, theta = 0):
    '''
    F = W / (s * cos(theta))
    '''

    return work / (distance * sp.cos(degree_to_radians(theta)))

def rotational_energy_from_I_omega(inertia, omega):
    '''
    K = 1 / 2 * I * omega^2
    '''

    return sp.Rational(1,2) * inertia * omega**2

def inertia_from_re_omega(rotational_energy, omega):
    '''
    I = 2 * K / omega^2
    '''

    return (2 * rotational_energy) / omega**2

def omega_from_re_I(rotational_energy, inertia):
    '''
    omega = sqrt(2 * K / I)
    '''

    omegaSqr = 2 * rotational_energy / inertia
    return sp.sqrt(omegaSqr)

# =================================
#
#   MOMENTUM
#
# =================================

def velocity_from_v_m_M_plastic_collision(mass_1, mass_2, velocity_1, velocity_2 = 0):
    '''
    v2 = (m1 * v1 + m2 * v2) / (m1 + m2)
    '''

    return (mass_1 * velocity_1 + mass_2 * velocity_2) / (mass_1 + mass_2)

# =================================
#
#   ROTATION
#
# =================================

def moment_of_inertia_cylinder(mass, radius_small, radius_large = None, switch_axis = False, lenght = 0, is_at_end = False):
    '''
    Remember a hoop is just a cylider where radius 1 and 2 are the same.
    Remember a solid cylinder one of the radi is just 0.
    You can only switch axis on a solid cylinder, or hoop, this also needs the lenght (radius_large is ignored, unless equal to radius_small)
    is_at_end is only for a thin (radius = 0) rod
    '''

    if switch_axis:
        if is_at_end:
            return (mass * lenght**2) / 3
        if radius_small == radius_large:
            return (mass * radius_small**2) / 2 
        return (mass * radius_small**2) / 4 + (mass * lenght**2) / 12

    if radius_large == None:
        return mass * radius_small**2

    return mass * (radius_small**2 + radius_large**2) / 2

def moment_of_inertia_sphere(mass, radius, is_shell = False):
    if is_shell:
        return (2 * mass * radius**2) / 3

    return (2 * mass * radius**2) / 5

def moment_of_inertia_slab(width, lenght, mass):
    return (mass * (width**2 + lenght**2)) / 12

def parallel_inertia(mass, inertia, displacement):
    return inertia + mass * displacement**2

# =================================
#
#   THERMODYNAMICS
#
# =================================

def themal_expansion_1D(length = None, alpha = None, temperature_change = None, expansion = None):
    d_L, a, L_0, d_T = sp.symbols('dL a L0 dT')

    eq = sp.Eq(d_L, a * L_0 * d_T)

    substitutions = {
        L_0: length,
        a: alpha,
        d_T: temperature_change,
        d_L: expansion
    }

    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq = eq.subs(substitutions)

    unknowns = [var for var in (d_L, a, L_0, d_T) if var not in substitutions]

    return sp.solve(eq, unknowns)

def themal_expansion_2D(length = None, alpha = None, temperature_change = None, expansion = None):
    d_L, a, L_0, d_T = sp.symbols('dL a L0 dT')

    eq = sp.Eq(d_L, 2 * a * L_0 * d_T)

    substitutions = {
        L_0: length,
        a: alpha,
        d_T: temperature_change,
        d_L: expansion
    }

    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq = eq.subs(substitutions)

    unknowns = [var for var in (d_L, a, L_0, d_T) if var not in substitutions]

    return sp.solve(eq, unknowns)

def themal_expansion_3D(length = None, beta = None, temperature_change = None, expansion = None):
    d_L, B, L_0, d_T = sp.symbols('dL B L0 dT')

    eq = sp.Eq(d_L, B * L_0 * d_T)

    substitutions = {
            L_0: length,
            B: beta,
            d_T: temperature_change,
            d_L: expansion
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq = eq.subs(substitutions)

    unknowns = [var for var in (d_L, B, L_0, d_T) if var not in substitutions]

    return sp.solve(eq, unknowns)

def alpha_beta_converter_thermal_expasion(alpha = None, beta = None):
    a, B = sp.symbols('a B')

    eq = sp.Eq(3 * a, B)

    substitutions = {
            a: alpha,
            B: beta,
        }
    

    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq = eq.subs(substitutions)

    # Find the remaining unknown variables
    unknowns = [var for var in (a, B) if var not in substitutions]

    return sp.solve(eq, unknowns)


def heat_transfer(heat_energy = None, mass = None, specific_heat = None, temperature_change = None):
    Q, m, c, d_T = sp.symbols('Q m c dT')

    eq = sp.Eq(Q, m * c * d_T)

    substitutions = {
            Q: heat_energy,
            m: mass,
            d_T: temperature_change,
            c: specific_heat
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq = eq.subs(substitutions)

    unknowns = [var for var in (Q, m, c, d_T) if var not in substitutions]

    return sp.solve(eq, unknowns)

def evaporation(mass = None, specific_vapor = None, energy = None):
    Q, m, c = sp.symbols('Q m c')
    
    eq = sp.Eq(Q, m * c)

    substitutions = {
            Q: energy,
            m: mass,
            c: specific_vapor
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq = eq.subs(substitutions)

    unknowns = [var for var in (Q, m, c) if var not in substitutions]

    return sp.solve(eq, unknowns)

def thermal_conductivity(rate_of_transfer = None, thermal_conductivity = None, area_of_contact = None, thickness = None, hot_side_temp = None, cold_side_temp = None):
    P, k, A, Th, Tc, d = sp.symbols('P k A Th Tc d')
        
    eq = sp.Eq(P, (k * A * (Th - Tc)) / d)

    substitutions = {
            P: rate_of_transfer,
            k: thermal_conductivity,
            A: area_of_contact,
            d: thickness,
            Th: hot_side_temp,
            Tc: cold_side_temp
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq = eq.subs(substitutions)

    unknowns = [var for var in (P, k, A, Th, Tc, d) if var not in substitutions]

    return sp.solve(eq, unknowns)

def ideal_gas_law(pressure = None, volume = None, amount_molecyles = None, amount_mol = None, temperature = None, internal_energy = None):
    p, V, N, n, t, E_int = sp.symbols('p V N n t E_int')
            
    eq1 = sp.Eq(p * V, N * boltzmann * t)
    eq2 = sp.Eq(p * V, n * gas_constant * t)
    eq3 = sp.Eq(E_int, 3/2 * N * boltzmann * t)

    substitutions = {
            p: pressure,
            V: volume,
            N: amount_molecyles,
            n: amount_mol,
            t: temperature,
            E_int: internal_energy
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)
    eq2 = eq2.subs(substitutions)
    eq3 = eq3.subs(substitutions)

    unknowns = [var for var in (p, V, N, n, t, E_int) if var not in substitutions]

    return {str(k): v for k, v in sp.solve((eq1, eq2, eq3), unknowns).items()}

def van_der_waals(pressure = None, volume = None, amount_molecyles = None, a = None, b = None, temperature = None):
    p, V, a_x, b_x, N, t = sp.symbols('p V a b N t')
            
    eq1 = sp.Eq((p + a_x(N/V)**2) * (V - N*b_x), N * boltzmann * t)

    substitutions = {
            p: pressure,
            V: volume,
            N: amount_molecyles,
            a_x: a,
            b_x: b,
            t: temperature
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (p, V, N, a_x, b_x, t) if var not in substitutions]

    return sp.solve(eq1, unknowns)

def molecyle_speed(v_root_mean_squared = None, v_most_probable = None, v_average = None, temperature = None, mass = None, molar_mass = None):
    v_rms, v_mp, v_avg, t, m, M = sp.symbols('v_rms v_mp v_avg t m M')
                
    eq1 = sp.Eq(v_rms, sp.sqrt((3 * boltzmann * t)/m))
    eq2 = sp.Eq(v_rms, sp.sqrt((3 * gas_constant * t)/M))
    eq3 = sp.Eq(v_mp, sp.sqrt((2 * boltzmann * t)/m))
    eq4 = sp.Eq(v_avg, sp.sqrt((8 * boltzmann * t)/(m * sp.pi)))

    substitutions = {
            v_rms: v_root_mean_squared,
            v_mp: v_most_probable,
            v_avg: v_average,
            t: temperature,
            m: mass,
            M: molar_mass
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)
    eq2 = eq2.subs(substitutions)
    eq3 = eq3.subs(substitutions)
    eq4 = eq4.subs(substitutions)

    unknowns = [var for var in (v_rms, v_mp, v_avg, t, m, M) if var not in substitutions]

    return {str(k): v for k, v in sp.solve((eq1, eq2, eq3, eq4), unknowns).items()}

def molar_heat_constant_volume(heat = None, mol = None, heat_capacity = None, temp_change = None, degrees_of_freedom = None):
    Q, n, C, dT, d = sp.symbols('Q n C dT d')
                    
    eq1 = sp.Eq(Q, n * C * dT)
    eq2 = sp.Eq(C, d / 2 * gas_constant)

    substitutions = {
            Q: heat,
            n: mol,
            C: heat_capacity,
            dT: temp_change,
            d: degrees_of_freedom,
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)
    eq2 = eq2.subs(substitutions)

    unknowns = [var for var in (Q, n, C, dT, d) if var not in substitutions]

    return {str(k): v for k, v in sp.solve((eq1, eq2), unknowns).items()}

def finds_speeds(temp, min_speed, max_speed, molar_mass):
    v = np.linspace(min_speed, max_speed, 1000)
    m = molar_mass / Avogadros_number
    f = (4 / np.sqrt(np.pi)) * (m / (2*boltzmann*temp))**1.5 * v**2 * np.exp(-m * v**2 / (2*boltzmann*temp))
    frac = trapezoid(f,v)
    return frac

def quasi_static_process_graph_linear(point_1_pressure = None, point_1_volume = None, point_2_pressure = None, point_2_volume = None, work = None):
    W, V1, V2, P1, P2, V = sp.symbols('W V1 V2 P1 P2 V')
            
    eq1 = sp.Eq(W, sp.Integral(P1 + (P2 - P1) / (V2 - V1) * (V - V1), (V, V1, V2)))

    substitutions = {
            W: work,
            V1: point_1_volume,
            P1: point_1_pressure,
            V2: point_2_volume,
            P2: point_2_pressure,
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (W, V1, V2, P1, P2) if var not in substitutions]
    eq1 = eq1.doit()
    return sp.solve(eq1, unknowns) 

def first_law_of_thermodynamics(energy = None, heat = None, work = None):
    E, Q, W = sp.symbols('E Q W')
                
    eq1 = sp.Eq(E, Q - W)

    substitutions = {
            W: work,
            E: energy,
            Q: heat,
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (W, E, Q) if var not in substitutions]
    return sp.solve(eq1, unknowns) 

def ideal_gas_isobar(temp1 = None, volume1 = None, temp2 = None, volume2 = None):
    T1, V1, T2, V2 = sp.symbols('T1 V1 T2 V2')
                    
    eq1 = sp.Eq(T1 / V1, T2 / V2)

    substitutions = {
            T1: temp1,
            T2: temp2,
            V1: volume1,
            V2: volume2,
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (T1, V1, T2, V2) if var not in substitutions]
    return sp.solve(eq1, unknowns) 

def motor_effeciency(efficiency = None, work = None, heat_hot = None, heat_cold = None, temp_hot = None, temp_cold = None):
    e, W, QH, QC, TH, TC = sp.symbols('e W QH QC TH TC')
                    
    eq1 = sp.Eq(e, W / QH)
    eq2 = sp.Eq(W / QH, (QH - QC) / QH)
    eq3 = sp.Eq(e, 1 - TC / TH)

    substitutions = {
            e: efficiency,
            W: work,
            QH: heat_hot,
            QC: heat_cold,
            TH: temp_hot,
            TC: temp_cold
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)
    eq2 = eq2.subs(substitutions)
    eq3 = eq3.subs(substitutions)

    unknowns = [var for var in (e, W, QH, QC, TH, TC) if var not in substitutions]
    try:
        return {str(k): v for k, v in sp.solve((eq1, eq2, eq3), unknowns).items()}
    except:
        return sp.solve((eq1, eq2, eq3), unknowns)

def cooler_coefficient_of_performance(coefficent_of_performance = None, heat_hot = None, heat_cold = None, work = None):
    KR, W, QH, QC = sp.symbols('e W QH QC')
                        
    eq1 = sp.Eq(KR, - QC / W)
    eq2 = sp.Eq(KR, - QC / (QC - QH))

    substitutions = {
            KR: coefficent_of_performance,
            W: work,
            QH: heat_hot,
            QC: heat_cold,
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)
    eq2 = eq2.subs(substitutions)

    unknowns = [var for var in (KR, W, QH, QC) if var not in substitutions]
    try:
        return {str(k): v for k, v in sp.solve((eq1, eq2), unknowns).items()}
    except:
        return sp.solve((eq1, eq2), unknowns)

def heat_pump_coefficient_of_performance(coefficent_of_performance = None, heat_hot = None, heat_cold = None, work = None, temp_hot = None, temp_cold = None):
    COP, W, QH, QC, TH, TC = sp.symbols('COP W QH QC TH TC')
                        
    eq1 = sp.Eq(COP, QH / W)
    eq2 = sp.Eq(COP, QH / (QC + QH))
    eq3 = sp.Eq(COP, TH / (TH - TC))

    substitutions = {
            COP: coefficent_of_performance,
            QH: heat_hot,
            QC: heat_cold,
            W: work,
            TH: temp_hot,
            TC: temp_cold
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)
    eq2 = eq2.subs(substitutions)
    eq3 = eq3.subs(substitutions)

    unknowns = [var for var in (COP, QH, QC, W, TH, TC) if var not in substitutions]
    try:
        return {str(k): v for k, v in sp.solve((eq1, eq2, eq3), unknowns).items()}
    except:
        return sp.solve((eq1, eq2, eq3), unknowns)


def entropy_isothermal(entropy = None, heat = None, temp = None):
    dS, Q, T = sp.symbols('dS Q T')
                        
    eq1 = sp.Eq(dS, Q / T)

    substitutions = {
            dS: entropy,
            Q: heat,
            T: temp,
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (dS, Q, T) if var not in substitutions]
    return sp.solve(eq1, unknowns) 

def entropy_heat_mass(entropy = None, mass = None, specific_heat = None, temp_start = None, temp_end = None):
    dS, m, c, Tf, Ti = sp.symbols('dS m c Tf Ti')
                            
    eq1 = sp.Eq(dS, m * c * sp.log(Tf / Ti))

    substitutions = {
            dS: entropy,
            m: mass,
            c: specific_heat,
            Tf: temp_end,
            Ti: temp_start,
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (dS, m, c, Tf, Ti) if var not in substitutions]
    return sp.solve(eq1, unknowns) 

# =================================
#
#   ELECTROMAGNETISM
#
# =================================

def coulombs_law(force = None, charge1 = None, charge2 = None, distance = None):
    F, q1, q2, r = sp.symbols('F q1 q2 r')
                            
    eq1 = sp.Eq(F, 1 / (4 * pi * vacuum_permittivity) * (q1 * q2) / (r**2))

    substitutions = {
            F: force,
            q1: charge1,
            q2: charge2,
            r: distance
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (F, q1, q2, r) if var not in substitutions]
    return sp.solve(eq1, unknowns)

def force_em(force = None, distance = None, charge = None, electric_field = None, work = None):
    F, d, q, E, W = sp.symbols('F d q E W')
                        
    eq1 = sp.Eq(W, F * d)
    eq2 = sp.Eq(F, E * q)

    substitutions = {
            F: force,
            d: distance,
            q: charge,
            E: electric_field,
            W: work
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)
    eq2 = eq2.subs(substitutions)

    unknowns = [var for var in (F, d, q, E, W) if var not in substitutions]
    try:
        return {str(k): v for k, v in sp.solve((eq1, eq2), unknowns).items()}
    except:
        return sp.solve((eq1, eq2), unknowns)

def electro_potential_energy(energy = None, charge1 = None, charge2 = None, distance = None):
    U, q1, q2, r = sp.symbols('U q1 q2 r')
                            
    eq1 = sp.Eq(U, 1 / (4 * pi * vacuum_permittivity) * (q1 * q2) / (r))

    substitutions = {
            U: energy,
            q1: charge1,
            q2: charge2,
            r: distance
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (U, q1, q2, r) if var not in substitutions]
    return sp.solve(eq1, unknowns)

def electric_field(field = None, charge = None, distance = None):
    E, q, r = sp.symbols('E q r')
                                
    eq1 = sp.Eq(E, 1 / (4 * pi * vacuum_permittivity) * (q) / (r**2))

    substitutions = {
            E: field,
            q: charge,
            r: distance
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (E,q,r) if var not in substitutions]
    return sp.solve(eq1, unknowns)

def field_of_infinite_plane(field = None, charge_density = None):
    E, sigma = sp.symbols('E sigma')
                                    
    eq1 = sp.Eq(E, sigma / (2 * vacuum_permittivity))

    substitutions = {
            E: field,
            sigma: charge_density
            }
    
    substitutions = {k: v for k, v in substitutions.items() if v is not None}

    eq1 = eq1.subs(substitutions)

    unknowns = [var for var in (E,sigma) if var not in substitutions]
    return sp.solve(eq1, unknowns)

# =================================
#
#   OTHER
#
# =================================


def velocity_from_dx_a_angle(length, theta, acceleration):
    '''
    v = sqrt((dx * a)/sin(theta))
    '''
    return sp.sqrt((length * acceleration)/(sp.sin(degree_to_radians(theta))))

def min_force_from_m_cof_angle(mass, coefficient_of_friction, angle, gravity = g):
    forceOfGravity = force_of_gravity(mass, gravity)

    return friction_force_from_fn_cof(forceOfGravity, coefficient_of_friction) / (sp.cos(degree_to_radians(angle)) + coefficient_of_friction * sp.sin(degree_to_radians(angle)))

def plot_and_optimize_polynomial(x, y, x_title = "", y_title = ""):
    def f(V,k,gamma):
        return k*V**-gamma

    param, cov = curve_fit(f,x,y)
    gamma = unc.ufloat(param[1], np.sqrt(np.diag(cov)[1]))
    k = unc.ufloat(param[0], np.sqrt(np.diag(cov)[1]))
    print("P(V) = (", k, ") * V**-({})".format(gamma))
    
    plt.figure()
    plt.xlabel(x_title)
    plt.ylabel(y_title)
    plt.plot(x,y,"+")
    vvals = np.linspace(x[0], x[-1], 100)
    plt.plot(vvals, f(vvals, *param), "--")
    plt.show()
