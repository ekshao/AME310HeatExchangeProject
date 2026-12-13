"""Engine / oil cooler / radiator steady + transient virtual laboratory.
Run: uv run streamlit run streamlit_app.py
The pure model uses only the standard library. Streamlit/Plotly are imported
inside interface functions, so model tests do not require UI dependencies.
Units in the model: W, kg/s, J/(kg K), W/K, Celsius; entropy uses kelvin.
"""
from dataclasses import dataclass, asdict, replace
import csv
import io
import json
import math
import zipfile


# ======================== THERMODYNAMIC MODEL ========================
@dataclass(frozen=True)
class Inputs:
    engine_heat_kw: float = 35.0  # heat absorbed by oil+coolant, NOT shaft power
    oil_heat_fraction: float = 0.20
    coolant_flow: float = 0.50
    oil_flow: float = 0.20
    air_flow: float = 1.20
    cp_coolant: float = 3600.0
    cp_oil: float = 2100.0
    cp_air: float = 1005.0
    ambient: float = 25.0
    oil_cooler_ua: float = 450.0
    radiator_ua: float = 900.0
    oil_arrangement: str = 'Counterflow'
    radiator_arrangement: str = 'Crossflow (both unmixed)'
    coolant_pressure: float = 200.0  # kPa absolute; constant, no hydraulic model
    oil_pressure: float = 400.0


SENSORS = {
    'engine_coolant': 'Engine coolant outlet',
    'engine_oil': 'Engine oil outlet',
    'radiator_in': 'Radiator coolant inlet',
    'radiator_out': 'Radiator coolant outlet',
}
DEFAULTS = asdict(Inputs())


def effectiveness(ua, c1, c2, arrangement):
    """epsilon-NTU: exact ideal counter/parallel; crossflow is an approximation.
    Crossflow both-unmixed correlation uses exponents 0.22 and 0.78.
    UAs and flows are independent design inputs, not convection correlations.
    """
    if not all(math.isfinite(x) for x in (ua,c1,c2)) or ua < 0 or min(c1,c2) <= 0:
        raise ValueError('UA must be nonnegative; capacity rates must be positive and finite.')
    cr=min(c1,c2)/max(c1,c2)
    ntu=ua/min(c1,c2)
    if arrangement not in ('Counterflow','Parallel flow','Crossflow (both unmixed)'):
        raise ValueError('Unknown heat-exchanger arrangement.')
    if ntu == 0:
        return 0.0
    if abs(1-cr) < 1e-9:
        counter=ntu/(1+ntu)
    else:
        num=-math.expm1(-ntu*(1-cr))
        counter=num/(1-cr+cr*num)
    if arrangement == 'Counterflow':
        return counter
    if arrangement == 'Parallel flow':
        return -math.expm1(-ntu*(1+cr))/(1+cr)
    eps=-math.expm1((ntu**.22/cr)*math.expm1(-cr*ntu**.78))
    # The empirical correlation can exceed the counterflow bound slightly at
    # extreme parameters. Apply the physical upper bound and document this.
    return min(eps,counter)


def solve(p):
    """Solve both closed fluid loops and fresh-air radiator simultaneously.

    Coolant: radiator OUT -> ENGINE -> OIL COOLER -> radiator IN -> OUT.
    Oil: oil cooler OUT -> ENGINE -> oil cooler IN -> OUT.
    Air: ambient -> radiator -> environment (once-through).

    Qo must leave the oil loop through its only sink, the oil cooler.
    Qr = Qc + Qo. Given eps and flow capacities, these constraints give a
    unique closed-form steady solution, not independently imposed temperatures.
    """
    vals=[v for v in asdict(p).values() if isinstance(v,(int,float))]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError('All inputs must be finite numbers.')
    if p.engine_heat_kw < 0 or not 0<=p.oil_heat_fraction<=1:
        raise ValueError('Engine heat must be nonnegative and oil fraction must lie from 0 to 1.')
    if min(p.coolant_flow,p.oil_flow,p.air_flow,p.cp_coolant,p.cp_oil,
           p.cp_air,p.coolant_pressure,p.oil_pressure)<=0:
        raise ValueError('All flow rates, specific heats, and absolute pressures must be positive.')
    if p.ambient<=-273.15 or min(p.oil_cooler_ua,p.radiator_ua)<0:
        raise ValueError('Ambient must exceed absolute zero and UAs must be nonnegative.')
    if p.oil_arrangement not in ('Counterflow','Parallel flow'):
        raise ValueError('Oil cooler must use counterflow or parallel flow.')
    if p.radiator_arrangement not in ('Crossflow (both unmixed)','Counterflow'):
        raise ValueError('Radiator must use crossflow or the ideal counterflow reference.')
    cc=p.coolant_flow*p.cp_coolant
    co=p.oil_flow*p.cp_oil
    ca=p.air_flow*p.cp_air
    eo=effectiveness(p.oil_cooler_ua,co,cc,p.oil_arrangement)
    er=effectiveness(p.radiator_ua,cc,ca,p.radiator_arrangement)
    ko=eo*min(co,cc); kr=er*min(cc,ca)
    total=p.engine_heat_kw*1000
    qo=total*p.oil_heat_fraction
    qc=total-qo
    # Zero-load and disconnected networks have nonunique equilibrium states.
    # Require connected exchangers even at zero load, yielding ambient equilibrium.
    if kr<=0:
        raise ValueError('Radiator has zero conductance: a unique cooled steady state cannot be calculated. Restore radiator UA.')
    if ko<=0:
        raise ValueError('Oil cooler has zero conductance: oil temperature is unbounded under oil heating, or undetermined at zero oil heating. Restore oil-cooler UA.')
    tri=p.ambient+total/kr
    tro=tri-total/cc
    tc=tro+qc/cc
    to=tc+qo/ko
    oil_return=to-qo/co
    air_out=p.ambient+total/ca
    oil_duty=ko*(to-tc)
    radiator_duty=kr*(tri-p.ambient)
    q_oil_from_temp=co*(to-oil_return)
    q_cooler_coolant=cc*(tri-tc)
    q_radiator_coolant=cc*(tri-tro)
    q_air=ca*(air_out-p.ambient)
    # Entropy generation for the two adiabatic exchangers, excluding engine.
    sg_oil=co*math.log((oil_return+273.15)/(to+273.15))
    sg_oil+=cc*math.log((tri+273.15)/(tc+273.15))
    sg_rad=cc*math.log((tro+273.15)/(tri+273.15))
    sg_rad+=ca*math.log((air_out+273.15)/(p.ambient+273.15))
    return dict(engine_coolant=tc,engine_oil=to,radiator_in=tri,radiator_out=tro,
                oil_return=oil_return,air_out=air_out,q_engine_coolant=qc,
                q_engine_oil=qo,q_total=total,q_oil_cooler=oil_duty,
                q_radiator=radiator_duty,q_air=q_air,
                oil_effectiveness=eo,radiator_effectiveness=er,
                oil_ntu=p.oil_cooler_ua/min(co,cc),radiator_ntu=p.radiator_ua/min(cc,ca),
                co=co,cc=cc,ca=ca,ko=ko,kr=kr,
                oil_entropy_generation=sg_oil,radiator_entropy_generation=sg_rad,
                oil_cooler_residual=q_oil_from_temp-q_cooler_coolant,
                engine_coolant_residual=cc*(tc-tro)-qc,
                oil_loop_residual=q_oil_from_temp-qo,
                radiator_residual=q_radiator_coolant-q_air,
                overall_residual=total-q_air,
                radiator_drop=tri-tro)



@dataclass(frozen=True)
class WarmupInputs:
    coolant_mass: float = 5.0  # effective well-mixed coolant storage, kg
    oil_mass: float = 4.0      # effective well-mixed oil storage, kg
    coolant_initial: float = 25.0
    oil_initial: float = 25.0


def simulate_warmup(p,w=WarmupInputs(),duration=60.0,dt=0.1):
    """Transient fluid storage + quasi-steady oil cooler/radiator.

    Tc and To are well-mixed heated engine-passage states. Effective loop fluid
    storage is concentrated in these two nodes. Pipe travel delays, exchanger
    thermal mass, engine metal storage, thermostat and fan switching are omitted.
    Engine heat and all flows/UAs are held constant from time zero.

    Hc dTc/dt = Qc + qoc - qr; Ho dTo/dt = Qo - qoc
    qoc = Ko(To-Tc); T3 = Tc + qoc/Cc
    qr = Kr(T3-Ta); T4 = T3 - qr/Cc

    Integral of qr is integrated as a third RK4 state so storage + rejected
    energy can be compared with Qengine*t. Unlike the steady solution, qoc can
    reverse during startup and qr need not equal engine heat at each instant.
    """
    steady=solve(p)  # validate inputs and obtain fixed exchanger conductances
    vals=list(asdict(w).values())+[duration,dt]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError('Warmup inputs must be finite.')
    if min(w.coolant_mass,w.oil_mass,duration,dt)<=0:
        raise ValueError('Fluid inventories, duration, and time step must be positive.')
    if min(w.coolant_initial,w.oil_initial)<=-273.15:
        raise ValueError('Initial temperatures must exceed absolute zero.')
    hc=w.coolant_mass*p.cp_coolant;ho=w.oil_mass*p.cp_oil
    ko=steady['ko'];kr=steady['kr'];cc=steady['cc']
    qc=steady['q_engine_coolant'];qo=steady['q_engine_oil']
    # Bound the step by the fastest linear decay scale for robust explicit RK4.
    rate=(ko*(1-kr/cc)+kr)/hc+ko/ho
    hmax=min(dt,0.25/max(rate,1e-12))
    n=max(1,math.ceil(duration/hmax))
    if n>200000:raise ValueError('Requested warmup resolution is too large.')
    h=duration/n
    def rates(state):
        tc,to,_=state
        qoc=ko*(to-tc)
        t3=tc+qoc/cc
        qr=kr*(t3-p.ambient)
        return [(qc+qoc-qr)/hc,(qo-qoc)/ho,qr]
    def record(t,state):
        tc,to,eout=state;qoc=ko*(to-tc);t3=tc+qoc/cc
        qr=kr*(t3-p.ambient);t4=t3-qr/cc
        stored=hc*(tc-w.coolant_initial)+ho*(to-w.oil_initial)
        return {'time_s':t,'engine_coolant':tc,'engine_oil':to,'radiator_in':t3,
                'radiator_out':t4,'q_oil_cooler_w':qoc,'q_radiator_w':qr,
                'stored_energy_j':stored,'rejected_energy_j':eout,
                'input_energy_j':steady['q_total']*t,
                'energy_residual_j':stored+eout-steady['q_total']*t}
    state=[w.coolant_initial,w.oil_initial,0.0]
    rows=[record(0.0,state)]
    for i in range(n):
        k1=rates(state)
        k2=rates([v+h*k/2 for v,k in zip(state,k1)])
        k3=rates([v+h*k/2 for v,k in zip(state,k2)])
        k4=rates([v+h*k for v,k in zip(state,k3)])
        state=[v+h*(a+2*b+2*c+d)/6 for v,a,b,c,d in zip(state,k1,k2,k3,k4)]
        rows.append(record((i+1)*h,state))
    return rows


def transient_validation_rows():
    p=Inputs();w=WarmupInputs();rows=[]
    def add(name,actual,expected,tol,unit):
        rows.append({'Check':name,'Calculated':actual,'Expected':expected,
                     'Absolute error':abs(actual-expected),'Tolerance':tol,
                     'Unit':unit,'Pass':abs(actual-expected)<=tol})
    runtime=simulate_warmup(p,w)
    add('Runtime starts at 0 s',runtime[0]['time_s'],0,1e-12,'s')
    add('Runtime ends at 60 s',runtime[-1]['time_s'],60,1e-10,'s')
    add('Initial engine coolant',runtime[0]['engine_coolant'],w.coolant_initial,1e-10,'°C')
    add('Transient energy residual maximum',max(abs(v['energy_residual_j']) for v in runtime),0,1e-6,'J')
    a=simulate_warmup(p,w,dt=.2)[-1];b=simulate_warmup(p,w,dt=.05)[-1]
    for key in SENSORS:
        add('Step refinement .2/.05 s: '+key,a[key],b[key],1e-5,'°C')
    zero=simulate_warmup(replace(p,engine_heat_kw=0),w)[-1]
    for key in SENSORS:add('Zero heat at ambient: '+key,zero[key],p.ambient,1e-9,'°C')
    eq=solve(p)
    stationary=simulate_warmup(p,WarmupInputs(coolant_initial=eq['engine_coolant'],oil_initial=eq['engine_oil']))[-1]
    for key in SENSORS:add('Equilibrium stays stationary: '+key,stationary[key],eq[key],1e-8,'°C')
    long=simulate_warmup(p,w,duration=3600,dt=.5)[-1]
    for key in SENSORS:add('Long-time limit equals steady: '+key,long[key],eq[key],1e-6,'°C')
    return rows

def component_rows(p,r):
    return [
        {'Component':'Engine: coolant passage','Mass flow (kg/s)':p.coolant_flow,
         'Inlet (°C)':r['radiator_out'],'Outlet (°C)':r['engine_coolant'],
         'Heat into stream (kW)':r['q_engine_coolant']/1000},
        {'Component':'Engine: oil passage','Mass flow (kg/s)':p.oil_flow,
         'Inlet (°C)':r['oil_return'],'Outlet (°C)':r['engine_oil'],
         'Heat into stream (kW)':r['q_engine_oil']/1000},
        {'Component':'Oil cooler: oil','Mass flow (kg/s)':p.oil_flow,
         'Inlet (°C)':r['engine_oil'],'Outlet (°C)':r['oil_return'],
         'Heat into stream (kW)':-r['q_oil_cooler']/1000},
        {'Component':'Oil cooler: coolant','Mass flow (kg/s)':p.coolant_flow,
         'Inlet (°C)':r['engine_coolant'],'Outlet (°C)':r['radiator_in'],
         'Heat into stream (kW)':r['q_oil_cooler']/1000},
        {'Component':'Radiator: coolant','Mass flow (kg/s)':p.coolant_flow,
         'Inlet (°C)':r['radiator_in'],'Outlet (°C)':r['radiator_out'],
         'Heat into stream (kW)':-r['q_radiator']/1000},
        {'Component':'Radiator: fresh air','Mass flow (kg/s)':p.air_flow,
         'Inlet (°C)':p.ambient,'Outlet (°C)':r['air_out'],
         'Heat into stream (kW)':r['q_air']/1000},
    ]


def cooler_profile(p,r,n=101):
    """Oil-cooler temperature profiles along oil flow; NOT a radiator profile."""
    k=p.oil_cooler_ua*((1/r['cc']-1/r['co']) if p.oil_arrangement=='Counterflow'
                      else -(1/r['cc']+1/r['co']))
    rows=[]
    for i in range(n):
        x=i/(n-1)
        fraction=x if abs(k)<1e-8 else math.expm1(k*x)/math.expm1(k)
        duty=r['q_engine_oil']*fraction
        cold=(r['radiator_in']-duty/r['cc'] if p.oil_arrangement=='Counterflow'
              else r['engine_coolant']+duty/r['cc'])
        rows.append({'Area fraction along oil flow':x,
                     'Oil (°C)':r['engine_oil']-duty/r['co'],'Coolant (°C)':cold})
    return rows


def csv_text(rows):
    if not rows: return ''
    buf=io.StringIO(); writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    return buf.getvalue()


def sweep(p,key,values):
    return [{**asdict(case),**solve(case)} for case in
            (replace(p,**{key:float(value)}) for value in values)]


def linspace(lo,hi,n=41):
    return [lo+(hi-lo)*i/(n-1) for i in range(n)]


def investigations(p):
    return [
        ('Engine heat absorbed','engine_heat_kw',linspace(5,70),
         'Higher absorbed engine heat raises all four sensor temperatures at fixed conductance and flow.'),
        ('Coolant circulation','coolant_flow',linspace(.15,1.2),
         'Flow changes both capacity ratios and temperature rises; UA is held fixed. Larger coolant delta-T alone does not indicate better cooling.'),
        ('Oil circulation','oil_flow',linspace(.08,.5),
         'Oil flow changes the oil cooler effectiveness and oil temperature rise; at steady state the same specified oil heat load must still leave through the cooler.'),
        ('Radiator airflow','air_flow',linspace(.25,3),
         'Fresh-air mass flow changes radiator effectiveness and air heat capacity. UA is independently fixed; no fan power is inferred.'),
        ('Radiator conductance','radiator_ua',linspace(200,2200),
         'A larger radiator UA reduces the air-to-coolant approach needed to reject the fixed engine heat load.'),
    ]


def independent_network(p):
    """Independent 5x5 linear solve by pivoted Gaussian elimination.
    Unknowns: [engine coolant, engine oil, radiator in, radiator out, oil return].
    This verifies loop closure independently of the explicit solver, while using
    the SAME specified exchanger correlations (not independent correlation data).
    """
    cc=p.coolant_flow*p.cp_coolant; co=p.oil_flow*p.cp_oil; ca=p.air_flow*p.cp_air
    ko=effectiveness(p.oil_cooler_ua,co,cc,p.oil_arrangement)*min(co,cc)
    kr=effectiveness(p.radiator_ua,cc,ca,p.radiator_arrangement)*min(cc,ca)
    qt=p.engine_heat_kw*1000; qo=qt*p.oil_heat_fraction; qc=qt-qo
    a=[
        [cc,0,0,-cc,0,qc],       # engine coolant
        [0,co,0,0,-co,qo],       # engine oil
        [-ko,ko,0,0,0,qo],      # oil cooler conductance
        [-cc,0,cc,0,0,qo],      # coolant gain in oil cooler
        [0,0,cc-kr,-cc,0,-kr*p.ambient],  # radiator balance + conductance
    ]
    for j in range(5):
        pivot=max(range(j,5),key=lambda i:abs(a[i][j]))
        a[j],a[pivot]=a[pivot],a[j]
        if abs(a[j][j])<1e-12: raise ValueError('Singular thermal network.')
        scale=a[j][j];a[j]=[v/scale for v in a[j]]
        for i in range(5):
            if i!=j:
                factor=a[i][j];a[i]=[v-factor*w for v,w in zip(a[i],a[j])]
    return dict(zip(['engine_coolant','engine_oil','radiator_in','radiator_out','oil_return'],[row[-1] for row in a]))


def validation_rows():
    rows=[]
    def add(name,actual,expected,tol,unit):
        rows.append({'Check':name,'Calculated':actual,'Expected':expected,
                     'Absolute error':abs(actual-expected),'Tolerance':tol,
                     'Unit':unit,'Pass':abs(actual-expected)<=tol})
    p=Inputs();r=solve(p)
    for key in ('oil_cooler_residual','engine_coolant_residual','oil_loop_residual',
                'radiator_residual','overall_residual'):
        add(key,r[key],0,1e-7,'W')
    # Hand benchmark: both exchangers counterflow; all C=100 W/K, UA=100.
    # eps=.5 -> K=50. Qtotal=1000 W, Qo=200 W, ambient=20 C.
    b=Inputs(engine_heat_kw=1,oil_heat_fraction=.2,coolant_flow=.1,oil_flow=.1,
             air_flow=.1,cp_coolant=1000,cp_oil=1000,cp_air=1000,
             ambient=20,oil_cooler_ua=100,radiator_ua=100,radiator_arrangement='Counterflow')
    rb=solve(b)
    for key,expected in [('radiator_in',40),('radiator_out',30),
                         ('engine_coolant',38),('engine_oil',42),('oil_return',40),('air_out',30)]:
        add('Hand benchmark: '+key,rb[key],expected,1e-9,'°C')
    zero=solve(replace(p,engine_heat_kw=0))
    for key in SENSORS:
        add('Zero heat: '+key,zero[key],p.ambient,1e-9,'°C')
    for key,value in independent_network(p).items():
        add('Independent network: '+key,r[key],value,1e-8,'°C')
    add('Radiator delta T = Q/Cc',r['radiator_drop'],r['q_total']/r['cc'],1e-9,'K')
    no_oil=solve(replace(p,oil_heat_fraction=0))
    add('Zero oil heating: cooler duty',no_oil['q_oil_cooler'],0,1e-8,'W')
    max_residual=0.; max_network=0.; bad=0; min_s=0.
    for load in (5,35,70):
        for flow in (.2,.5,1.):
            for air in (.4,1.2,3.):
                for arrangement in ('Crossflow (both unmixed)','Counterflow'):
                    case=replace(p,engine_heat_kw=load,coolant_flow=flow,
                                 air_flow=air,radiator_arrangement=arrangement)
                    rr=solve(case);nr=independent_network(case)
                    max_residual=max(max_residual,*(abs(rr[k]) for k in (
                        'oil_cooler_residual','engine_coolant_residual','oil_loop_residual','radiator_residual','overall_residual')))
                    max_network=max(max_network,*(abs(rr[k]-nr[k]) for k in nr))
                    min_s=min(min_s,rr['oil_entropy_generation'],rr['radiator_entropy_generation'])
                    if not (rr['engine_oil']>=rr['engine_coolant']-1e-8 and
                            rr['radiator_in']>=rr['engine_coolant']-1e-8 and
                            rr['engine_coolant']>=rr['radiator_out']-1e-8 and
                            rr['radiator_out']>=case.ambient-1e-8 and
                            0<=rr['oil_effectiveness']<=1 and 0<=rr['radiator_effectiveness']<=1): bad+=1
    add('162-case maximum balance residual',max_residual,0,1e-6,'W')
    add('162-case maximum independent network error',max_network,0,1e-7,'°C')
    add('162-case physical violations',bad,0,0,'count')
    add('162-case negative entropy minimum',min_s,0,1e-7,'W/K')
    return rows


# ======================== VISUALIZATION ========================
PALETTE=['#FFC72C','#FF5555','#FFA64D','#67D4D0']


FONT_IMPORT = "@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@400;500;600;700&family=Orbitron:wght@500;600;700&display=swap');"
NUMBER_FONT = "'Orbitron', 'Arial Black', sans-serif"
CAPTION_FONT = "'Chakra Petch', 'Trebuchet MS', sans-serif"


def diagram_svg(p,r,animate=True):
    """Separated pipe lanes and sensor cards on a fixed-coordinate SVG canvas.
    Sensor cards never sit on a pipe; ports terminate on device boundaries.
    Animation is illustrative and moves only along external connecting pipes.
    This pure function can be inspected/rendered without Streamlit installed.
    """
    paths=[
        ('oil_hot','M330 320 H600','#ff6666'),
        ('oil_return','M600 390 H330','#ff6666'),
        ('engine_coolant','M330 510 H600','#ffc72c'),
        ('radiator_in','M820 510 H1060','#ffc72c'),
        ('radiator_out','M1160 590 V690 H205 V560','#ffc72c'),
    ]
    pipes='';dots=''
    for name,path,color in paths:
        pipes+=f'<path id="pipe_{name}" d="{path}" stroke="{color}" stroke-width="5" fill="none" stroke-linejoin="round"/>'
        if animate:
            for delay in (0,1.4):
                dots+=f'<circle r="5" fill="#fff4d6" stroke="{color}" stroke-width="2"><animateMotion dur="2.8s" begin="-{delay}s" repeatCount="indefinite" path="{path}"/></circle>'
    def card(x,y,title,value,accent,width=215,sensor=''):
        # Dedicated 74px-high annotation region; pipe lanes are outside it.
        return f'''<g class="sensor-card" data-sensor="{sensor}" data-box="{x},{y},{width},74">
        <rect x="{x}" y="{y}" width="{width}" height="74" rx="9" fill="#321213" stroke="{accent}" stroke-opacity="0.65"/>
        <rect x="{x}" y="{y+12}" width="3" height="49" rx="1" fill="{accent}"/>
        <text class="tag" x="{x+15}" y="{y+24}" fill="#e3c9bd">{title}</text>
        <text class="readout" x="{x+15}" y="{y+56}" fill="{accent}">{value:.1f} °C</text></g>'''
    cards=''.join([
        card(360,225,'T2 / ENGINE OIL',r['engine_oil'],'#ff7777',220,'T2'),
        card(360,414,'COOLED OIL RETURN',r['oil_return'],'#ffaaaa',220),
        card(360,540,'T1 / ENGINE COOLANT',r['engine_coolant'],'#ffc72c',220,'T1'),
        card(840,415,'T3 / RADIATOR INLET',r['radiator_in'],'#ffc72c',200,'T3'),
        card(840,600,'T4 / RADIATOR OUTLET',r['radiator_out'],'#ffc72c',260,'T4'),
    ])
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 780" width="1440" height="780" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Engine, oil cooler, and radiator. Red oil pipes, gold coolant pipes, cyan fresh-air arrows. Four separate sensor cards identify temperatures.">
    <style>
    text {{font-family:{CAPTION_FONT};}}
    .tag {{font-size:13px;font-weight:600;letter-spacing:1px;}}
    .readout {{font-family:{NUMBER_FONT};font-size:23px;font-weight:600;}}
    .device {{font-size:21px;font-weight:700;letter-spacing:1.3px;fill:#fff4d6;}}
    .note {{font-size:15px;fill:#dfc9bf;}}
    .detail {{font-size:16px;font-weight:600;fill:#fff4d6;}}
    </style>
    <rect width="1440" height="780" rx="16" fill="#20090c"/>
    <path d="M28 30 H52 L60 38 H84" fill="none" stroke="#ffc72c" stroke-width="3"/>
    <text x="100" y="40" class="device">THERMAL CIRCUIT / STEADY OPERATING POINT</text>
    <g class="tag"><path d="M80 94H115" stroke="#ff6666" stroke-width="5"/><text x="129" y="99" fill="#ffc0c0">OIL CIRCUIT</text>
    <path d="M330 94H365" stroke="#ffc72c" stroke-width="5"/><text x="379" y="99" fill="#ffe5a0">COOLANT CIRCUIT</text>
    <path d="M630 94H665" stroke="#67d4d0" stroke-width="5"/><text x="679" y="99" fill="#a3e9e6">FRESH AIR / ONCE THROUGH</text></g>
    <text x="80" y="175" class="note">ENGINE → OIL COOLER → RADIATOR → ENGINE</text>
    <text x="80" y="216" class="tag" fill="#ffc72c">01 / HEAT SOURCE</text>
    <text x="600" y="216" class="tag" fill="#ffc72c">02 / OIL-TO-COOLANT</text>
    <text x="1060" y="391" class="tag" fill="#ffc72c">03 / HEAT REJECTION</text>
    {pipes}
    <rect x="80" y="240" width="250" height="320" rx="14" fill="#4b151c" stroke="#b44a4a" stroke-width="2"/>
    <path d="M98 253H125L138 266H156" fill="none" stroke="#ffc72c" stroke-width="2"/>
    <text x="205" y="291" class="device" text-anchor="middle">ENGINE</text>
    <rect x="102" y="310" width="206" height="104" rx="8" fill="#341015"/>
    <text x="205" y="340" class="tag" text-anchor="middle" fill="#ffaaaa">OIL HEATING</text>
    <text x="205" y="372" class="detail" text-anchor="middle">+{r['q_engine_oil']/1000:.1f} kW</text>
    <text x="205" y="398" class="note" text-anchor="middle">Oil leaves at T2</text>
    <rect x="102" y="433" width="206" height="104" rx="8" fill="#362411"/>
    <text x="205" y="461" class="tag" text-anchor="middle" fill="#ffc72c">COOLANT HEATING</text>
    <text x="205" y="493" class="detail" text-anchor="middle">+{r['q_engine_coolant']/1000:.1f} kW</text>
    <text x="205" y="520" class="note" text-anchor="middle">Coolant leaves at T1</text>
    <rect x="600" y="240" width="220" height="320" rx="14" fill="#411920" stroke="#b44a4a" stroke-width="2"/>
    <text x="710" y="280" class="device" text-anchor="middle">OIL COOLER</text>
    <rect x="620" y="303" width="180" height="106" rx="8" fill="#341015"/>
    <text x="710" y="339" class="tag" text-anchor="middle" fill="#ffaaaa">OIL PASSAGE</text>
    <text x="710" y="368" class="note" text-anchor="middle">Hot oil → cooled oil</text>
    <path d="M640 429H780" stroke="#dca76e" stroke-width="2"/>
    <text x="710" y="451" class="note" text-anchor="middle">Heat through wall</text>
    <rect x="620" y="470" width="180" height="67" rx="8" fill="#362411"/>
    <text x="710" y="494" class="tag" text-anchor="middle" fill="#ffc72c">COOLANT PASSAGE</text>
    <text x="710" y="522" class="detail" text-anchor="middle">+{r['q_oil_cooler']/1000:.1f} kW</text>
    <rect x="1060" y="420" width="200" height="170" rx="14" fill="#2b2820" stroke="#9b854b" stroke-width="2"/>
    <g stroke="#62563b" stroke-width="2"><path d="M1082 437V573M1095 437V573M1108 437V573M1121 437V573M1134 437V573M1147 437V573M1160 437V573M1173 437V573M1186 437V573M1199 437V573M1212 437V573M1225 437V573M1238 437V573"/></g>
    <rect x="1074" y="465" width="172" height="80" rx="6" fill="#242119"/>
    <text x="1160" y="493" class="device" text-anchor="middle">RADIATOR</text>
    <text x="1160" y="525" class="detail" text-anchor="middle">−{r['q_radiator']/1000:.1f} kW to air</text>
    <path d="M462 312L475 320L462 328" fill="none" stroke="#ffaaaa" stroke-width="3"/>
    <path d="M468 382L455 390L468 398" fill="none" stroke="#ffaaaa" stroke-width="3"/>
    <path d="M462 502L475 510L462 518M935 502L948 510L935 518" fill="none" stroke="#ffe5a0" stroke-width="3"/>
    <path d="M665 682L652 690L665 698M197 624L205 611L213 624" fill="none" stroke="#ffe5a0" stroke-width="3"/>
    {cards}
    <text x="450" y="662" class="tag" fill="#ffe5a0">COOLANT RETURN TO ENGINE</text>
    <text x="1340" y="412" class="tag" text-anchor="middle" fill="#a3e9e6">FRESH AIR</text>
    <text x="1340" y="439" class="detail" text-anchor="middle">{p.ambient:.1f} °C</text>
    <path d="M1410 460H1275M1289 452L1275 460L1289 468" fill="none" stroke="#67d4d0" stroke-width="4"/>
    <path d="M1275 550H1410M1396 542L1410 550L1396 558" fill="none" stroke="#67d4d0" stroke-width="4"/>
    <text x="1340" y="587" class="tag" text-anchor="middle" fill="#a3e9e6">WARM AIR</text>
    <text x="1340" y="614" class="detail" text-anchor="middle">{r['air_out']:.1f} °C</text>
    <path d="M80 725H1360" stroke="#632930"/>
    <text x="80" y="755" class="note">Separate fluids • closed oil and coolant circuits • arrows show flow direction</text>
    <text x="1360" y="755" class="tag" text-anchor="end" fill="#bba69d">SSSF / NO TRANSIENT CLOCK</text>
    {dots}</svg>'''


def system_diagram(p,r,animate=True):
    import streamlit.components.v1 as components
    svg=diagram_svg(p,r,animate)
    # A min-width canvas keeps captions readable; narrow windows can scroll.
    # Fixed viewport height fits inside the iframe, preventing vertical cropping.
    components.html(f'''<html><head><meta name="viewport" content="width=device-width, initial-scale=1"/>
    <style>{FONT_IMPORT}
    html,body{{margin:0;background:#20090c;color:#fff4d6;}}
    .diagram-scroll{{width:100%;overflow-x:auto;overflow-y:hidden;border-radius:14px;}}
    svg{{display:block;width:100%;min-width:1100px;height:610px;}}
    </style></head><body><div class="diagram-scroll">{svg}</div></body></html>''',height=635,scrolling=False)


def themed_figure(title,xlabel,ylabel):
    import plotly.graph_objects as go
    fig=go.Figure()
    fig.update_layout(title=title,xaxis_title=xlabel,yaxis_title=ylabel,
                      paper_bgcolor='#210606',plot_bgcolor='#2e1010',
                      font=dict(color='#fff4d6',family='Chakra Petch, Trebuchet MS, sans-serif'),
                      colorway=PALETTE,height=370,
                      margin=dict(l=50,r=20,t=55,b=50),legend=dict(orientation='h',y=1.16))
    return fig


def measurement_rows(r):
    locations=['Coolant leaving engine, before oil cooler','Oil leaving engine, before oil cooler',
               'Coolant leaving oil cooler, entering radiator','Coolant leaving radiator, entering engine']
    return [{'Sensor':f'T{i+1}','Measurement':label,'Location':loc,'Temperature (°C)':r[key]}
            for i,((key,label),loc) in enumerate(zip(SENSORS.items(),locations))]


def runtime_graph(p,prefix):
    import streamlit as st
    st.subheader('Coolant temperature during the first minute')
    st.caption('Engine heat is switched on at t = 0 and held constant. Circulation and fresh airflow remain on. This is a lumped transient prediction, not recorded sensor data or a live clock.')
    with st.expander('Initial conditions and fluid inventories',expanded=False):
        ambient_start=st.checkbox('Start both fluids at ambient temperature',value=True,key=prefix+'_ambient_start')
        initial=p.ambient if ambient_start else st.number_input('Initial fluid temperature (°C)',0.,140.,25.,1.,key=prefix+'_runtime_initial')
        a,b=st.columns(2)
        mass_c=a.number_input('Coolant inventory (kg)',.5,20.,5.,.5,key=prefix+'_coolant_mass')
        mass_o=b.number_input('Oil inventory (kg)',.5,15.,4.,.5,key=prefix+'_oil_mass')
        st.caption('Inventories are stored fluid masses, not mass flow rates. Storage is concentrated in well-mixed engine-passage nodes. Defaults are illustrative; engine metal, transport delays, and radiator thermal storage are omitted.')
    w=WarmupInputs(coolant_mass=mass_c,oil_mass=mass_o,coolant_initial=initial,oil_initial=initial)
    history=simulate_warmup(p,w,duration=60.,dt=.1)
    fig=themed_figure('Coolant warmup / 0–60 s','Engine runtime (s)','Coolant temperature (°C)')
    for key,label,color,dash in [
        ('engine_coolant','T1 · Engine coolant outlet','#ffc72c','solid'),
        ('radiator_in','T3 · Radiator inlet','#ff7777','dash'),
        ('radiator_out','T4 · Radiator outlet','#67d4d0','dot')]:
        fig.add_scatter(x=[v['time_s'] for v in history],y=[v[key] for v in history],
                        mode='lines',name=label,line=dict(color=color,dash=dash,width=3))
    fig.update_layout(height=460,hovermode='x unified',
                      margin=dict(l=55,r=20,t=110,b=55),
                      legend=dict(orientation='h',y=1.02,yanchor='bottom',x=0))
    fig.update_xaxes(range=[0,60],dtick=10)
    st.plotly_chart(fig,use_container_width=True,key=prefix+'_runtime')
    last=history[-1]
    st.write(f"**At 60 s:** engine coolant **{last['engine_coolant']:.2f} °C** · radiator inlet **{last['radiator_in']:.2f} °C** · radiator outlet **{last['radiator_out']:.2f} °C**")
    st.caption('The oil cooler remains physically connected, but its temperature-versus-position graph has been removed. Oil/coolant heat exchange can reverse during warmup if coolant heats faster than oil.')
    if max(v[k] for v in history for k in ('engine_coolant','radiator_in','radiator_out'))>st.session_state.get('coolant_limit',105.):
        st.warning('The runtime prediction exceeds the selected coolant temperature limit. Single-phase validity is not checked.')
    with st.expander('Transient energy balance'):
        st.latex(r'M_c c_{p,c}\frac{dT_c}{dt}=\dot Q_c+\dot Q_{oc}-\dot Q_r')
        st.latex(r'M_o c_{p,o}\frac{dT_o}{dt}=\dot Q_o-\dot Q_{oc}')
        st.caption(f"At 60 s: input {last['input_energy_j']/1000:.3f} kJ = stored {last['stored_energy_j']/1000:.3f} kJ + rejected {last['rejected_energy_j']/1000:.3f} kJ. Residual {last['energy_residual_j']:.3e} J. Integrated with RK4; requested step 0.1 s (automatically reduced for fast thermal dynamics).")
    st.download_button('Download 60-second temperature history',csv_text(history),'coolant_60_seconds.csv','text/csv',key=prefix+'_runtime_csv')
    st.download_button('Download runtime setup',json.dumps({'steady_inputs':asdict(p),'transient_inputs':asdict(w),'duration_s':60,'requested_dt_s':.1},indent=2),
                       'coolant_runtime_setup.json','application/json',key=prefix+'_runtime_setup')


def show_results(p,r,*,prefix='live',animate=True,limits=None):
    import streamlit as st
    import pandas as pd
    st.subheader('Steady-state sensor predictions')
    cols=st.columns(4)
    for i,(key,label) in enumerate(SENSORS.items()):
        cols[i].metric(f'T{i+1} · {label}',f'{r[key]:.2f} °C')
    st.caption('The cards and diagram show eventual steady conditions, not readings at 60 seconds. T1 is coolant at the engine outlet, not engine metal temperature. T2 is oil at the engine outlet, not a sump-average temperature. T3/T4 measure coolant, not radiator metal or air.')
    system_diagram(p,r,animate)
    st.dataframe(pd.DataFrame(measurement_rows(r)),hide_index=True,use_container_width=True)
    st.subheader('Where the engine heat goes')
    cols=st.columns(4)
    for c,label,val in zip(cols,['Engine → coolant','Engine → oil','Oil → coolant','Radiator → air'],
                            [r['q_engine_coolant'],r['q_engine_oil'],r['q_oil_cooler'],r['q_radiator']]):
        c.metric(label,f'{val/1000:.2f} kW')
    st.caption('At steady state the oil cooler must remove the specified oil heat load, and the radiator must reject the complete specified engine heat load. Smaller UA raises equilibrium temperatures; it does not make energy disappear.')
    coolant_limit,oil_limit=limits or (st.session_state.get('coolant_limit',105.),st.session_state.get('oil_limit',130.))
    if r['engine_coolant']>coolant_limit or r['radiator_in']>coolant_limit:
        st.warning(f'Coolant exceeds the selected {coolant_limit:.0f} °C operating limit at one or more hot locations.')
    if r['engine_oil']>oil_limit:
        st.warning(f'Engine oil exceeds the selected {oil_limit:.0f} °C operating limit.')
    if max(r[k] for k in SENSORS)>180:
        st.error('Predicted equilibrium is very hot. The constant-property, single-phase teaching model is being extrapolated; this does not establish a physically achievable liquid operating state.')
    st.caption('Operating limits are user-selected teaching targets, not fluid boiling points or manufacturer-approved limits. No phase-property check is performed.')
    tabs=st.tabs(['Coolant over 60 seconds','Circuit temperatures','Component states','Energy & validation'])
    with tabs[0]:
        runtime_graph(p,prefix)
    with tabs[1]:
        fig=themed_figure('Steady coolant temperatures around one circuit','Measurement location','Temperature (°C)')
        fig.add_scatter(x=['Radiator outlet','Engine outlet','Radiator inlet','Radiator outlet'],
                        y=[r['radiator_out'],r['engine_coolant'],r['radiator_in'],r['radiator_out']],
                        mode='lines+markers',name='Coolant',line_shape='linear')
        st.plotly_chart(fig,use_container_width=True,key=prefix+'_circuit')
        st.caption('Connecting segments show steady bulk states around the circuit, not elapsed time. The first tab provides the separate runtime simulation.')
    with tabs[2]:
        st.dataframe(pd.DataFrame(component_rows(p,r)),hide_index=True,use_container_width=True)
        st.write(f'Coolant pressure: {p.coolant_pressure:.0f} kPa abs; oil pressure: {p.oil_pressure:.0f} kPa abs. Both are constant by assumption.')
        st.caption('Each closed stream has equal inlet/outlet mass flow. Heater passages receive prescribed thermal energy; shaft work is zero in the modeled components. Pump work and pressure losses are omitted.')
    with tabs[3]:
        rows=[{'Balance':key,'Residual (W)':r[key]} for key in (
            'engine_coolant_residual','oil_loop_residual','oil_cooler_residual','radiator_residual','overall_residual')]
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.write(f"Oil cooler: ε = {r['oil_effectiveness']:.4f}, NTU = {r['oil_ntu']:.4f}; radiator: ε = {r['radiator_effectiveness']:.4f}, NTU = {r['radiator_ntu']:.4f}.")
        st.write(f"Entropy generated: oil cooler {r['oil_entropy_generation']:.4f} W/K; radiator {r['radiator_entropy_generation']:.4f} W/K.")
        st.caption('Engine entropy generation is not calculated without a heat-source temperature model. The complete loop rejects Qengine to ambient air. Small balance residuals are consistency checks; see Validation for independent network and hand benchmarks.')
    st.download_button('Download operating case (JSON)',json.dumps({'model_version':2,'inputs':asdict(p),'results':r},indent=2),
                       'engine_thermal_case.json','application/json',key=prefix+'_json')
    st.download_button('Download sensor measurements (CSV)',csv_text(measurement_rows(r)),
                       'temperature_sensors.csv','text/csv',key=prefix+'_sensors')


# ======================== INTERFACE ========================
def reset_controls():
    import streamlit as st
    for key,value in DEFAULTS.items(): st.session_state[key]=value
    st.session_state['equipment_on']=True
    st.session_state['animate']=True
    st.session_state['coolant_limit']=105.
    st.session_state['oil_limit']=130.


def controls():
    import streamlit as st
    for key,value in DEFAULTS.items(): st.session_state.setdefault(key,value)
    st.session_state.setdefault('equipment_on',True)
    st.session_state.setdefault('animate',True)
    st.session_state.setdefault('coolant_limit',105.)
    st.session_state.setdefault('oil_limit',130.)
    with st.sidebar:
        page=st.radio('Main menu',['Overview','System laboratory','Mission mode','Compare cases',
                                   'Five investigations','Validation','Theory & report guide'],key='page')
        st.button('Reset operating controls',on_click=reset_controls)
        st.subheader('Engine thermal load')
        st.slider('Heat absorbed by oil + coolant (kW)',0.,80.,step=1.,key='engine_heat_kw')
        st.slider('Fraction of heat entering oil',0.,.5,step=.01,key='oil_heat_fraction')
        st.caption('Remaining heat enters coolant directly. This is fluid heat load, not fuel power or mechanical engine output.')
        st.subheader('Circulation and cooling')
        st.slider('Coolant mass flow (kg/s)',.15,1.2,step=.01,key='coolant_flow')
        st.slider('Oil mass flow (kg/s)',.08,.50,step=.01,key='oil_flow')
        st.slider('Fresh-air mass flow (kg/s)',.25,3.,step=.05,key='air_flow')
        st.slider('Ambient air temperature (°C)',0.,50.,step=1.,key='ambient')
        st.slider('Oil-cooler UA (W/K)',50.,1200.,step=10.,key='oil_cooler_ua')
        st.slider('Radiator UA (W/K)',200.,2200.,step=25.,key='radiator_ua')
        st.selectbox('Oil cooler arrangement',['Counterflow','Parallel flow'],key='oil_arrangement')
        st.selectbox('Radiator model',['Crossflow (both unmixed)','Counterflow'],key='radiator_arrangement',
                     help='Crossflow uses a both-unmixed approximation. Counterflow is an ideal reference, not a claim about a real radiator layout.')
        with st.expander('Properties and operating limits'):
            for label,key in [('Coolant cp (J/kg·K)','cp_coolant'),('Oil cp (J/kg·K)','cp_oil'),('Air cp (J/kg·K)','cp_air')]:
                st.number_input(label,min_value=500.,max_value=5000.,step=25.,key=key)
            st.number_input('Coolant pressure (kPa absolute)',100.,1000.,step=10.,key='coolant_pressure')
            st.number_input('Oil pressure (kPa absolute)',100.,1000.,step=10.,key='oil_pressure')
            st.number_input('Coolant temperature limit (°C)',70.,140.,step=1.,key='coolant_limit')
            st.number_input('Oil temperature limit (°C)',90.,180.,step=1.,key='oil_limit')
        st.checkbox('Equipment running (laboratory)',key='equipment_on')
        st.checkbox('Animate circulation',key='animate')
        st.caption('Cards show steady operating conditions; the 60-second curve adds transient fluid storage. Thermostat, fan curves, hydraulic losses, engine-metal storage, and boiling remain omitted.')
    return page,Inputs(**{k:st.session_state[k] for k in DEFAULTS})


def free_play(p):
    import streamlit as st
    st.subheader('Connected engine cooling system')
    if not st.session_state.equipment_on:
        st.info('Equipment stopped. Turn on Equipment running to calculate the circulating steady state. Stagnant fluids and engine heat accumulation require a transient model.')
        return
    r=solve(p)
    show_results(p,r,animate=st.session_state.animate)
    name=st.text_input('Case name',value=f"Case {len(st.session_state.cases)+1}")
    if st.button('Save case for comparison'):
        if len(st.session_state.cases)>=20: st.warning('20-case session limit reached. Export or clear cases in Compare cases.')
        else:
            st.session_state.cases.append({'name':name.strip() or 'Unnamed case','inputs':asdict(p),'results':r})
            st.success('Saved for comparison in this session. Export saved cases to keep them after closing the app.')


def compare_page():
    import streamlit as st
    import pandas as pd
    st.subheader('Compare operating conditions')
    uploaded=st.file_uploader('Restore a previously exported v2 case collection',type='json',key='case_upload')
    if st.button('Import uploaded collection',disabled=uploaded is None):
        try:
            payload=json.loads(uploaded.getvalue())
            if payload.get('model_version')!=2 or not isinstance(payload.get('cases'),list):
                raise ValueError('Use a v2 saved_cases.json collection from this app.')
            if not 1<=len(payload['cases'])<=20: raise ValueError('Collection must contain 1–20 cases.')
            imported=[]
            for item in payload['cases']:
                p=Inputs(**item['inputs'])
                imported.append({'name':str(item.get('name','Imported'))[:100],'inputs':asdict(p),'results':solve(p)})
            st.session_state.cases=imported
            st.success('Cases restored and recalculated.')
        except (ValueError,TypeError,KeyError,AttributeError) as exc: st.error(f'Cannot import: {exc}')
    if st.button('Clear saved cases'): st.session_state.cases=[]
    cases=st.session_state.cases
    if not cases:
        st.info('Save cases in System laboratory, or import an exported collection.');return
    st.download_button('Export all saved cases',json.dumps({'model_version':2,'cases':cases},indent=2),'saved_cases.json','application/json')
    if len(cases)<2: st.info('Save at least two cases for a comparison.');return
    selected=st.multiselect('Cases to compare',list(range(len(cases))),default=list(range(min(2,len(cases)))),
                            format_func=lambda i:f"{i+1}: {cases[i]['name']}")
    if not selected:return
    rows=[]
    for i in selected:
        c=cases[i];rows.append({'Case':f"{i+1}: {c['name']}",**c['inputs'],**c['results']})
    frame=pd.DataFrame(rows)
    st.dataframe(frame.set_index('Case').T,use_container_width=True)
    fig=themed_figure('The four temperature sensors','Sensor location','Temperature (°C)')
    for i in selected:
        c=cases[i]
        fig.add_scatter(x=list(SENSORS.values()),y=[c['results'][k] for k in SENSORS],mode='markers+lines',name=f"{i+1}: {c['name']}")
    st.plotly_chart(fig,use_container_width=True)
    st.download_button('Download comparison CSV',csv_text(rows),'case_comparison.csv','text/csv')
    st.caption('Lines connect discrete sensor values for comparison, not a common physical path. Mass accumulation and pump/shaft work are zero by assumption; no storage volume is modeled.')


def mission_page():
    import streamlit as st
    st.subheader('Engineering missions')
    st.caption('Missions use the default 35 kW engine, 20% oil heat fraction, and fixed properties. Sidebar design settings do not alter the mission scenario.')
    mission=st.selectbox('Mission',['Cool a loaded engine','Restore a degraded radiator','Protect engine oil'],key='mission')
    base=Inputs()
    if mission=='Cool a loaded engine':
        st.write('At 45 kW heat load, keep engine coolant and radiator inlet ≤105 °C and engine oil ≤130 °C. Adjust fresh airflow; use as little as possible.')
        flow=st.slider('Mission air flow (kg/s)',.25,3.,.60,.01,key='mission_air')
        p=replace(base,engine_heat_kw=45,air_flow=flow)
        passed=lambda r:max(r['engine_coolant'],r['radiator_in'])<=105 and r['engine_oil']<=130
        variable='air_flow';lo=.25;hi=3.; limits=(105.,130.)
    elif mission=='Restore a degraded radiator':
        st.write('Restore radiator conductance at 35 kW. Keep both hot coolant readings ≤100 °C and engine oil ≤125 °C, with the smallest radiator UA.')
        ua=st.slider('Mission radiator UA (W/K)',200.,2200.,300.,5.,key='mission_rad')
        p=replace(base,radiator_ua=ua)
        passed=lambda r:max(r['engine_coolant'],r['radiator_in'])<=100 and r['engine_oil']<=125
        variable='radiator_ua';lo=200.;hi=2200.; limits=(100.,125.)
    else:
        st.write('At 35 kW, keep engine oil ≤110 °C. Improve oil-cooler conductance while holding all flows and radiator size fixed. Minimize oil-cooler UA.')
        ua=st.slider('Mission oil-cooler UA (W/K)',50.,1200.,150.,5.,key='mission_oil')
        p=replace(base,oil_cooler_ua=ua)
        passed=lambda r:r['engine_oil']<=110
        variable='oil_cooler_ua';lo=50.;hi=1200.; limits=(105.,110.)
    r=solve(p)
    show_results(p,r,prefix='mission',animate=st.session_state.animate,limits=limits)
    achievable=passed(solve(replace(p,**{variable:hi})))
    optimum=None
    if achievable:
        if passed(solve(replace(p,**{variable:lo}))):optimum=lo
        else:
            for _ in range(60):
                mid=(lo+hi)/2
                if passed(solve(replace(p,**{variable:mid}))):hi=mid
                else:lo=mid
            optimum=hi
    if passed(r):
        st.success('Mission constraints achieved.')
        if optimum is not None:
            st.metric('Design setting above minimum required',f'{max(0,getattr(p,variable)/optimum-1)*100:.2f}%')
    else:st.warning('Mission constraints not yet met. Adjust the mission control and inspect all affected sensors.')
    with st.expander('Reference design and scoring'):
        st.write(f'Minimum feasible {variable}: {optimum:.5f}' if optimum is not None else 'No feasible setting in the stated interval.')
        st.caption('Reference minimum found by bisection using the same teaching model. The score is excess airflow or conductance, not energy use or vehicle efficiency.')
    st.download_button('Download mission evidence',json.dumps({'mission':mission,'inputs':asdict(p),'results':r,'passed':passed(r)},indent=2),
                       'mission_evidence.json','application/json')


def investigation_page(p):
    import streamlit as st
    st.subheader('Five system investigations')
    st.write('Each sweep changes one input and recalculates the whole connected system. Other inputs stay at the sidebar baseline. All four temperature sensors appear on each graph.')
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('baseline.json',json.dumps(asdict(p),indent=2))
        for i,(name,key,values,explanation) in enumerate(investigations(p),1):
            rows=sweep(p,key,values)
            with st.expander(f'{i}. {name}',expanded=True):
                st.write(explanation)
                units={'engine_heat_kw':'Engine heat (kW)','coolant_flow':'Coolant flow (kg/s)',
                       'oil_flow':'Oil flow (kg/s)','air_flow':'Air flow (kg/s)','radiator_ua':'Radiator UA (W/K)'}
                fig=themed_figure(name,units[key],'Temperature (°C)')
                for sensor,label in SENSORS.items():
                    fig.add_scatter(x=[v[key] for v in rows],y=[v[sensor] for v in rows],name=label,mode='lines')
                st.plotly_chart(fig,use_container_width=True,key='investigation_'+key)
                st.download_button('Download sweep CSV',csv_text(rows),f'{i}_{key}.csv','text/csv',key='sweep_'+key)
                z.writestr(f'{i}_{key}.csv',csv_text(rows))
                z.writestr(f'{i}_{key}.html',fig.to_html(full_html=True,include_plotlyjs=True))
    st.download_button('Download all investigations and interactive graphs',memory.getvalue(),'five_system_investigations.zip','application/zip')


def theory_page():
    import streamlit as st
    st.subheader('Three connected thermal devices')
    st.markdown('''**1. Engine:** two prescribed heating passages, one for oil and one for coolant. This is not a combustion-cycle model.

**2. Oil-to-coolant cooler:** transfers the oil heat load into the coolant without mixing.

**3. Radiator:** transfers the full engine heat load from coolant to fresh ambient air.

**Coolant circuit:** radiator outlet → engine → oil cooler → radiator inlet → radiator outlet.

**Oil circuit:** oil-cooler outlet → engine → oil-cooler inlet → oil-cooler outlet.

The app predicts fluid bulk temperatures at the labeled ports. It does not measure a real sensor or predict engine-block, oil-sump-average, or radiator-metal temperature.''')
    st.latex(r'Q_o=f_o Q_E,\qquad Q_c=(1-f_o)Q_E,\qquad C_j=\dot m_j c_{p,j}')
    st.latex(r'NTU=UA/C_{\min},\qquad C_r=C_{\min}/C_{\max},\qquad K=\varepsilon C_{\min}')
    st.latex(r'\varepsilon_{counter}=\frac{1-e^{-NTU(1-C_r)}}{1-C_re^{-NTU(1-C_r)}};\quad C_r=1:\ \varepsilon=\frac{NTU}{1+NTU}')
    st.latex(r'\varepsilon_{parallel}=\frac{1-e^{-NTU(1+C_r)}}{1+C_r}')
    st.latex(r'\varepsilon_{cross}\approx1-\exp\left[\frac{NTU^{0.22}}{C_r}\left(e^{-C_r NTU^{0.78}}-1\right)\right]')
    st.caption('Crossflow both-unmixed is an empirical approximation and is bounded above by the ideal counterflow effectiveness for physical consistency. Oil cooler uses counterflow or parallel flow; radiator uses crossflow or an explicitly idealized counterflow reference.')
    st.latex(r'T_{rad,in}=T_a+Q_E/K_r,\qquad T_{rad,out}=T_{rad,in}-Q_E/C_c')
    st.latex(r'T_{engine,c}=T_{rad,out}+Q_c/C_c')
    st.latex(r'T_{engine,o}=T_{engine,c}+Q_o/K_o')
    st.latex(r'T_{oil,return}=T_{engine,o}-Q_o/C_o,\qquad T_{air,out}=T_a+Q_E/C_a')
    st.latex(r'Q_{oil\ cooler}=Q_o,\qquad Q_{radiator}=Q_E=Q_o+Q_c')
    st.markdown('''**Why radiator inlet and engine coolant differ:** oil adds heat to coolant between those two ports. Their difference equals Qo/Cc. This sensor separation depends on the chosen piping order.

**Why low UA raises temperatures:** with a fixed engine heat load, a steady system must still reject the same energy. It needs a larger temperature difference to do so. Zero cooling conductance or stopped circulation cannot support this steady heated-loop solution.

**Steady model assumptions:** steady state; constant liquid/air specific heats; no phase change; no leakage; no mixing of oil and coolant; insulated pipes; negligible kinetic/potential energy changes; zero pressure drops and omitted pump work; fixed UA independent of flow. Fresh air is once-through, not recirculated.

**Separate runtime model:** the first graph integrates two well-mixed fluid storage nodes for 60 seconds. Coolant and oil inventories and initial temperatures determine the warmup response. The oil cooler and radiator are treated as quasi-steady at each integration step. At equilibrium this model returns the same sensor temperatures as the steady network. Engine heat, mass flows, and UA remain constant throughout each run.\n\n**Excluded from both models:** thermostat/bypass operation, fan and pump curves, engine-metal storage, radiator-metal storage, pipe transport delays, boiling, variable properties, fuel-to-shaft efficiency, and other heat losses. Default properties, inventories, and limits are illustrative.

**Report and demonstration:** obtain approval for the revised scope, describe the boundary and sensor locations, include ≥4 pages with equations/assumptions, numerical model, validation evidence, five investigations, at least two-case comparison, engineering interpretation, GUI/mission screenshots, and a short presentation if required. The app produces simulation evidence; collect your own operation screenshots and interpretation.

**Numerical method:** explicit thermal-network solution; the Validation page checks hand-solvable temperatures and an independently assembled 5×5 linear system with pivoted Gaussian elimination. The independent system shares the same UA/effectiveness correlations, so it checks network assembly but does not experimentally validate those correlations. A 162-case grid tests residuals and physical bounds. The steady model has no time step. The separate runtime model uses RK4 integration, an energy-storage balance, step refinement, zero-load equilibrium checks, and convergence back to the steady solution.

**References:**
- [TESPy heat-exchanger documentation: effectiveness–NTU and approximate both-unmixed crossflow relation](https://tespy.readthedocs.io/en/dev/api/tespy.components.heat_exchangers.html)
- [ASHRAE Handbook: heat transfer and heat exchangers](https://handbook.ashrae.org/handbooks/F25/SI/f25_ch04/f25_ch04_si.aspx)
- [Streamlit documentation](https://docs.streamlit.io/)''')


def main():
    import streamlit as st
    import pandas as pd
    st.set_page_config(page_title='Engine Thermal System Lab',page_icon='🏎️',layout='wide')
    st.markdown('<style>'+FONT_IMPORT+"""
    .stApp {background:#210606;color:#fff4d6;}
    h1,h2,h3 {color:#ffc72c;font-family:'Chakra Petch','Trebuchet MS',sans-serif !important;
             font-weight:700;letter-spacing:0.025em;}
    [data-testid="stSidebar"] {background:#500d0d;}
    [data-testid="stMetric"] {background:linear-gradient(135deg,#59101a,#330c12);
        border:1px solid #a76728;border-left:4px solid #ffc72c;
        border-radius:8px;padding:17px 15px;min-height:120px;}
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
        color:#ffc72c;font-family:'Orbitron','Arial Black',sans-serif !important;
        font-size:clamp(24px,2.25vw,42px) !important;font-weight:600;
        font-variant-numeric:tabular-nums;letter-spacing:-0.02em;line-height:1.25;}
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
        font-family:'Chakra Petch','Trebuchet MS',sans-serif !important;
        font-size:13px !important;font-weight:600;letter-spacing:0.045em;
        text-transform:uppercase;white-space:normal;}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        font-family:'Chakra Petch','Trebuchet MS',sans-serif !important;
        font-size:14px;letter-spacing:0.018em;line-height:1.65;}
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] label p,
    .stButton button, .stDownloadButton button {
        font-family:'Chakra Petch','Trebuchet MS',sans-serif !important;
        font-weight:600;letter-spacing:0.025em;}
    </style>""",unsafe_allow_html=True)
    st.title('🏎️ Engine Thermal System Lab')
    st.caption('Engine heating • circulating oil and coolant • oil cooler • air-cooled radiator')
    st.session_state.setdefault('cases',[])
    page,p=controls()
    if page=='Overview':
        st.subheader('Four temperatures. One connected thermal system.')
        st.write('The engine heats oil and coolant. The oil cooler transfers oil heat into the coolant, and the radiator rejects the combined load to ambient air. Temperatures are calculated together from thermal loads, flow rates, and exchanger conductance.')
        r=solve(p)
        show_results(p,r,prefix='overview',animate=st.session_state.animate)
        st.info('Use System laboratory to save operating cases. Mission mode has fixed scenarios. Compare cases supports export/import. Five investigations produces graphs and data for your report.')
        return
    if page=='Theory & report guide':theory_page();return
    if page=='Validation':
        st.subheader('Thermal-network validation')
        rows=validation_rows()+transient_validation_rows();passed=sum(x['Pass'] for x in rows)
        if passed==len(rows):st.success(f'{passed}/{len(rows)} quantitative checks passed.')
        else:st.error(f'{len(rows)-passed} checks failed.')
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.download_button('Download validation CSV',csv_text(rows),'system_validation.csv','text/csv')
        st.caption('Hand benchmark uses equal heat-capacity rates and ideal counterflow exchangers. The independent 5×5 solve checks thermal-network closure, not the experimental accuracy of the chosen correlations. Mass continuity is imposed in each circulating stream.')
        return
    if page=='Compare cases':compare_page();return
    if page=='Mission mode':mission_page();return
    try:
        solve(p)
        if page=='System laboratory':free_play(p)
        elif page=='Five investigations':investigation_page(p)
    except ValueError as exc:st.error(str(exc))


if __name__=='__main__':
    main()
