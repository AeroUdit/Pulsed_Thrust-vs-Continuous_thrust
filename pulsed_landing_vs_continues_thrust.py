import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# -----------------------------
# 5000kg CLASS LANDER SPECS
# -----------------------------
G = 9.81
RHO = 1.225
CD = 0.82
AREA = 4.5
DT = 0.005      
M_START = 5000.0 
H_START = 1000  

# ENGINE MODES
P_OFF  = 0.0
P_LOW  = 40000.0    
P_MED  = 120000.0   
P_HIGH = 300000.0   

def run_simulation(aggression_factor):
    results = []
    for mode in ["adaptive_pulsed", "spacex_optimal"]:
        t, h, v, m = 0, H_START, 50, M_START 
        landed = False
        data = {'t': [], 'h': [], 'v': [], 'fuel': [], 'thrust': []}
        
        pulse_timer = 0
        current_pulse_t = 0

        while t < 100:
            if not landed:
                # 1. THE PHYSICS GOVERNOR
                a_req = (v**2 / (2 * h)) if h > 0.1 else 0
                # Using 1.0 as base perfection, slider adds/removes aggression
                f_req = m * (a_req + G) * aggression_factor

                T_eff = 0
                if mode == "spacex_optimal":
                    # SpaceX restricted to 40% floor (100kN) of a 250kN engine
                    if f_req > 100000: 
                        T_eff = np.clip(f_req, 100000, 250000)
                
                else: 
                    # --- PURE PULSED LOGIC ---
                    if t >= pulse_timer:
                        if f_req < 140000: 
                            T_eff, p_dur = P_OFF, 0.05 
                        elif f_req < 240000:
                            T_eff, p_dur = P_MED, 0.02
                        else:
                            T_eff, p_dur = P_HIGH, 0.01 
                        
                        pulse_timer = t + p_dur
                        current_pulse_t = T_eff
                    else:
                        T_eff = current_pulse_t

                # 2. FLIGHT CALCULATIONS
                burn = T_eff / (300 * G) 
                drag = 0.5 * RHO * CD * AREA * (v**2) * np.sign(v)
                accel = G - (drag/m) - (T_eff/m)
                
                v += accel * DT
                h -= v * DT
                m -= burn * DT
                
                if h <= 0: 
                    h, v, landed = 0, 0, True
            
            data['t'].append(t); data['h'].append(h)
            data['v'].append(v); data['fuel'].append(M_START - m)
            data['thrust'].append(T_eff)
            t += DT
        results.append(data)
    return results[0], results[1]

# -----------------------------
# GRAPHING ENGINE
# -----------------------------
fig, (ax_h, ax_v, ax_t, ax_f) = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
plt.subplots_adjust(bottom=0.15, hspace=0.3)

ax_slider = plt.axes([0.2, 0.05, 0.6, 0.02])
s_agg = Slider(ax_slider, 'Aggression', 0.95, 1.1, valinit=1.02)

def update(val):
    p, s = run_simulation(s_agg.val)
    for ax in [ax_h, ax_v, ax_t, ax_f]: ax.clear()
    
    # 1. Altitude
    ax_h.plot(p['t'], p['h'], 'b-', label='Pulsed')
    ax_h.plot(s['t'], s['h'], 'k--', alpha=0.5, label='SpaceX')
    ax_h.set_ylabel("Height (m)"); ax_h.legend(); ax_h.grid(True)
    
    # 2. Velocity (ADDED SPACEX)
    ax_v.plot(p['t'], p['v'], 'r-', label='Pulsed Velocity')
    ax_v.plot(s['t'], s['v'], 'k--', alpha=0.4, label='SpaceX Velocity')
    ax_v.set_ylabel("Velocity (m/s)"); ax_v.grid(True); ax_v.legend()

    # 3. Thrust (ADDED SPACEX)
    ax_t.step(p['t'], p['thrust'], 'm-', where='post', label='Pulsed Thrust')
    ax_t.plot(s['t'], s['thrust'], 'k:', alpha=0.6, label='SpaceX Throttle')
    ax_t.set_ylabel("Thrust (N)"); ax_t.grid(True); ax_t.legend()

    # 4. Fuel
    p_fuel, s_fuel = p['fuel'][-1], s['fuel'][-1]
    ax_f.plot(p['t'], p['fuel'], 'g-', label=f"Pulsed Final: {p_fuel:.1f}kg")
    ax_f.plot(s['t'], s['fuel'], 'k--', label=f"SpaceX Final: {s_fuel:.1f}kg")
    ax_f.set_ylabel("Fuel (kg)"); ax_f.set_xlabel("Time (s)"); ax_f.grid(True); ax_f.legend()
    
    fig.canvas.draw_idle()

s_agg.on_changed(update)
update(None)
plt.show()
