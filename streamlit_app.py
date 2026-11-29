"""AME 310 virtual oil-cooler laboratory.
Run: python -m streamlit run streamlit_app.py
Calculation functions are independent of Streamlit; all temperatures are Celsius
unless an absolute temperature is explicitly required. Units: kg/s, J/(kg K), W.
"""
from dataclasses import dataclass, asdict, replace
import io
import json
import math
import zipfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components


# --------------------- THERMODYNAMIC MODEL ---------------------
@dataclass(frozen=True)
class Inputs:
    oil_in: float = 130.0
    coolant_in: float = 75.0
    oil_flow: float = 0.15
    coolant_flow: float = 0.20
    cp_oil: float = 2100.0
    cp_coolant: float = 3600.0
    ua: float = 300.0
    arrangement: str = 'Counterflow'
    oil_pressure: float = 400.0  # kPa absolute; no pressure drop in this model
    coolant_pressure: float = 200.0


def solve(p):
    """Constant-cp, insulated, single-phase exchanger; positive flow only.
    Oil is the hot stream; reverse-temperature cases are rejected.
    Pressures are displayed assumptions.
    """
    numbers = [v for v in asdict(p).values() if isinstance(v, (int, float))]
    if not all(math.isfinite(v) for v in numbers):
        raise ValueError('All numeric inputs must be finite.')
    if min(p.oil_flow, p.coolant_flow, p.cp_oil, p.cp_coolant,
           p.oil_pressure, p.coolant_pressure) <= 0:
        raise ValueError('Flow rates, specific heats, and absolute pressures must be positive.')
    if min(p.oil_in, p.coolant_in) <= -273.15 or p.ua < 0:
        raise ValueError('Temperatures must exceed absolute zero and UA must be nonnegative.')
    if p.oil_in < p.coolant_in:
        raise ValueError('Oil inlet must be at least as warm as coolant inlet for cooling mode.')
    if p.arrangement not in ('Counterflow', 'Parallel flow'):
        raise ValueError('Unknown flow arrangement.')
    ch, cc = p.oil_flow*p.cp_oil, p.coolant_flow*p.cp_coolant
    cmin, cmax = min(ch, cc), max(ch, cc)
    cr, ntu = cmin/cmax, p.ua/cmin
    if p.arrangement == 'Parallel flow':
        eff = -math.expm1(-ntu*(1+cr))/(1+cr)
    elif abs(1-cr) < 1e-9:
        eff = ntu/(1+ntu)
    else:
        numerator = -math.expm1(-ntu*(1-cr))
        eff = numerator/(1-cr+cr*numerator)
    qmax = cmin*(p.oil_in-p.coolant_in)
    q = eff*qmax
    hot_out, cold_out = p.oil_in-q/ch, p.coolant_in+q/cc
    qh, qc = ch*(p.oil_in-hot_out), cc*(cold_out-p.coolant_in)
    ds = ch*math.log((hot_out+273.15)/(p.oil_in+273.15))
    ds += cc*math.log((cold_out+273.15)/(p.coolant_in+273.15))
    return dict(oil_out=hot_out, coolant_out=cold_out, q=q, qmax=qmax,
                effectiveness=eff, ntu=ntu, cr=cr, ch=ch, cc=cc,
                oil_heat=qh, coolant_heat=qc, residual=qh-qc,
                relative_error=abs(qh-qc)/max(abs(q), 1.0)*100,
                entropy_generation=ds)


def profiles(p, n=101):
    """Exact spatial profiles versus fraction of area along the oil direction.
    This is position, not elapsed time. UA is uniform per unit area fraction.
    """
    r = solve(p)
    x = np.linspace(0, 1, n)
    k = p.ua*((1/r['cc']-1/r['ch']) if p.arrangement == 'Counterflow'
              else -(1/r['cc']+1/r['ch']))
    fraction = x if abs(k) < 1e-8 else np.expm1(k*x)/np.expm1(k)
    cumulative = r['q']*fraction
    oil = p.oil_in-cumulative/r['ch']
    coolant = (r['coolant_out']-cumulative/r['cc']
               if p.arrangement == 'Counterflow'
               else p.coolant_in+cumulative/r['cc'])
    return pd.DataFrame({'Area fraction along oil flow': x,
                         'Oil (°C)': oil, 'Coolant (°C)': coolant})


def numerical_reference(p, n=200):
    """Independent RK4 spatial ODE integration with linear shooting for counterflow.
    Integrates dTh/dx=-UA(Th-Tc)/Ch. Counterflow has dTc/dx<0
    when x follows the oil direction. No effectiveness equation is used here.
    """
    ch, cc = p.oil_flow*p.cp_oil, p.coolant_flow*p.cp_coolant
    sign = -1 if p.arrangement == 'Counterflow' else 1
    def integrate(cold_left):
        y = np.array([p.oil_in, cold_left], dtype=float)
        h = 1/n
        def f(z):
            duty = p.ua*(z[0]-z[1])
            return np.array([-duty/ch, sign*duty/cc])
        for _ in range(n):
            k1=f(y); k2=f(y+h*k1/2); k3=f(y+h*k2/2); k4=f(y+h*k3)
            y += h*(k1+2*k2+2*k3+k4)/6
        return y
    if sign == 1:
        end = integrate(p.coolant_in)
        return end[0], end[1]
    y0, y1 = integrate(p.coolant_in), integrate(p.coolant_in+1)
    cold_left = p.coolant_in+(p.coolant_in-y0[1])/(y1[1]-y0[1])
    end = integrate(cold_left)
    return end[0], cold_left


def validation_table():
    """Benchmarks and limits, including checks independent of the main formula."""
    rows=[]
    def check(name, actual, expected, tol, unit=''):
        error=abs(actual-expected)
        rows.append({'Check':name,'Calculated':actual,'Expected':expected,
                     'Absolute error':error,'Tolerance':tol,'Unit':unit,'Pass':error<=tol})
    base=Inputs()
    r=solve(base)
    check('First law, reference case',r['residual'],0,1e-8,'W')
    check('UA = 0: no heat transfer',solve(replace(base,ua=0))['q'],0,1e-10,'W')
    check('Equal inlet temperatures',solve(replace(base,oil_in=75))['q'],0,1e-10,'W')
    # Hand-solvable benchmark: Ch=Cc=100 W/K, NTU=1, epsilon=0.5.
    equal=Inputs(oil_in=120,coolant_in=20,oil_flow=.1,coolant_flow=.1,
                 cp_oil=1000,cp_coolant=1000,ua=100)
    eq=solve(equal)
    check('Equal-capacity benchmark: heat rate',eq['q'],5000,1e-8,'W')
    check('Equal-capacity benchmark: oil outlet',eq['oil_out'],70,1e-9,'°C')
    check('Equal-capacity benchmark: coolant outlet',eq['coolant_out'],70,1e-9,'°C')
    for arr in ('Counterflow','Parallel flow'):
        p=replace(base,arrangement=arr); exact=solve(p)
        for n in (20,100,400):
            hot,cold=numerical_reference(p,n)
            check(f'{arr}, RK4 {n} cells, oil',hot,exact['oil_out'],1e-4,'°C')
            check(f'{arr}, RK4 {n} cells, coolant',cold,exact['coolant_out'],1e-4,'°C')
    max_error=0.; min_entropy=0.; violations=0
    for flow in (.02,.1,.5):
        for ua in (0,100,1500):
            for arr in ('Counterflow','Parallel flow'):
                p=replace(base,coolant_flow=flow,ua=ua,arrangement=arr)
                a=solve(p); max_error=max(max_error,abs(a['residual']))
                min_entropy=min(min_entropy,a['entropy_generation'])
                if not (0<=a['effectiveness']<=1 and
                        p.coolant_in-1e-8<=a['oil_out']<=p.oil_in+1e-8 and
                        p.coolant_in-1e-8<=a['coolant_out']<=p.oil_in+1e-8):
                    violations+=1
    check('18-case energy residual maximum',max_error,0,1e-7,'W')
    check('18-case negative entropy minimum',min_entropy,0,1e-8,'W/K')
    check('18-case physical-bound violations',violations,0,0,'count')
    return pd.DataFrame(rows)


def investigations(p):
    """One-variable sweeps; each case otherwise holds the supplied inputs fixed."""
    jobs=[('1_coolant_flow','coolant_flow',np.linspace(.02,.6,45)),
          ('2_oil_flow','oil_flow',np.linspace(.03,.4,45)),
          ('3_coolant_temperature','coolant_in',np.linspace(20,min(100,p.oil_in),45)),
          ('4_exchanger_UA','ua',np.linspace(0,1500,45)),
          ('5_flow_arrangement','ua',np.linspace(0,1500,45))]
    result={}
    for name,key,values in jobs:
        rows=[]
        for arr in (('Counterflow','Parallel flow') if name.startswith('5') else (p.arrangement,)):
            for value in values:
                case=replace(p,**{key:float(value),'arrangement':arr})
                rows.append({**asdict(case),**solve(case)})
        result[name]=(key,pd.DataFrame(rows))
    return result


# --------------------- VISUALIZATION FUNCTIONS ---------------------
def diagram(p,r,animate=True):
    """Self-contained SVG animation; no external scripts or assets."""
    reverse=p.arrangement=='Counterflow'
    left_c=r['coolant_out'] if reverse else p.coolant_in
    right_c=p.coolant_in if reverse else r['coolant_out']
    coolant_path='M680 210 L120 210' if reverse else 'M120 210 L680 210'
    circles=''
    for color,path in [('#ff9559','M120 100 L680 100'),('#63cfff',coolant_path)]:
        for delay in (0, .7, 1.4, 2.1):
            if animate:
                circles+=f'<circle r="6" fill="{color}"><animateMotion dur="2.8s" begin="-{delay}s" repeatCount="indefinite" path="{path}"/></circle>'
    arrow='←' if reverse else '→'
    components.html(f'''<div style="background:#101e31;border-radius:16px;padding:8px;font-family:Arial;color:#eaf1ff">
    <svg viewBox="0 0 800 300" width="100%" height="300" preserveAspectRatio="xMidYMid meet" style="display:block;" role="img" aria-label="Two separated liquid streams in an oil cooler">    <rect x="175" y="50" width="450" height="205" rx="20" fill="#1b304b" stroke="#6984a2"/>
    <path d="M80 100H720" stroke="#883d23" stroke-width="28"/>
    <path d="M80 210H720" stroke="#1d557f" stroke-width="28"/>
    <path d="M190 150H610" stroke="#b9c6d6" stroke-width="5"/>
    <g fill="#fbc875" font-size="24"><text x="290" y="144">↓</text><text x="390" y="144">↓</text><text x="490" y="144">↓</text></g>
    <g fill="#eaf1ff" font-size="17" text-anchor="middle">
    <text x="105" y="68">Oil inlet</text><text x="105" y="139">{p.oil_in:.1f} °C</text>
    <text x="695" y="68">Oil outlet</text><text x="695" y="139">{r['oil_out']:.1f} °C</text>
    <text x="400" y="82">OIL →</text><text x="400" y="195">COOLANT {arrow}</text>
    <text x="105" y="185">{'Outlet' if reverse else 'Inlet'}</text><text x="105" y="247">{left_c:.1f} °C</text>
    <text x="695" y="185">{'Inlet' if reverse else 'Outlet'}</text><text x="695" y="247">{right_c:.1f} °C</text>
    <text x="400" y="282">Heat transferred internally: {r['q']/1000:.2f} kW • fluids stay separated</text></g>
    {circles}</svg></div>''',height=350)

def line_chart(df,x,ys,title):
    fig=go.Figure()
    for col in ys:
        fig.add_trace(go.Scatter(x=df[x],y=df[col],name=col,mode='lines'))
    fig.update_layout(title=title,xaxis_title=x,yaxis_title='Temperature (°C)',
                      template='plotly_dark',height=350,margin=dict(t=50,b=40,l=45,r=15))
    return fig


def state_table(p,r):
    return pd.DataFrame([
        ['Oil inlet',p.oil_in,p.oil_pressure,p.oil_flow,0.0],
        ['Oil outlet',r['oil_out'],p.oil_pressure,p.oil_flow,p.cp_oil*(r['oil_out']-p.oil_in)/1000],
        ['Coolant inlet',p.coolant_in,p.coolant_pressure,p.coolant_flow,0.0],
        ['Coolant outlet',r['coolant_out'],p.coolant_pressure,p.coolant_flow,p.cp_coolant*(r['coolant_out']-p.coolant_in)/1000]],
        columns=['State','Temperature (°C)','Pressure (kPa abs)','Mass flow (kg/s)',
                 'h − stream inlet h (kJ/kg)'])


def show_results(p,animate=True):
    r=solve(p)
    cols=st.columns(4)
    for c,label,value in zip(cols,['Oil outlet','Coolant outlet','Heat transfer','Effectiveness'],
                            [f"{r['oil_out']:.2f} °C",f"{r['coolant_out']:.2f} °C",
                             f"{r['q']/1000:.2f} kW",f"{r['effectiveness']:.1%}"]):
        c.metric(label,value)
    diagram(p,r,animate)
    st.dataframe(state_table(p,r),hide_index=True,use_container_width=True)
    st.caption('Enthalpy is referenced separately to each stream inlet. Pressure is constant by assumption; shaft work = 0 W; external heat loss = 0 W.')
    st.plotly_chart(line_chart(profiles(p),'Area fraction along oil flow',
                              ['Oil (°C)','Coolant (°C)'],'Temperature through the exchanger'),use_container_width=True)
    st.caption('The horizontal axis is position/area, not time. In counterflow, coolant enters at the right.')
    oil_limit=st.session_state.get('oil_limit',105.)
    coolant_limit=st.session_state.get('coolant_limit',110.)
    if r['oil_out']>oil_limit:
        st.warning(f'Oil outlet exceeds your selected {oil_limit:.0f} °C operating target.')
    if r['coolant_out']>coolant_limit:
        st.warning(f'Coolant outlet exceeds your selected {coolant_limit:.0f} °C operating target. Liquid-phase validity needs a separate property check.')
    if r['q']<1e-6:
        st.info('No heat transfer: check UA and the inlet temperature difference.')
    if p.arrangement=='Counterflow' and r['coolant_out']>r['oil_out']:
        st.info('Coolant outlet is warmer than oil outlet. This can occur in counterflow because these outlets are at opposite ends.')
    with st.expander('Live conservation and performance checks'):
        st.write(f"Oil heat loss = {r['oil_heat']:.8f} W; coolant heat gain = {r['coolant_heat']:.8f} W")
        st.write(f"Energy residual = {r['residual']:.3e} W ({r['relative_error']:.3e}% of duty)")
        st.write(f"Oil mass residual = 0 kg/s; coolant mass residual = 0 kg/s (imposed steady-flow continuity).")
        st.write(f"NTU = {r['ntu']:.4f}; capacity ratio = {r['cr']:.4f}; entropy generation = {r['entropy_generation']:.5f} W/K")
        st.caption('A small first-law residual is an algebraic consistency check, not independent validation. See Validation for benchmarks and numerical comparisons.')
    payload={'inputs':asdict(p),'results':r,'model':'constant-cp single-phase epsilon-NTU, fixed UA'}
    st.download_button('Download current case (JSON)',json.dumps(payload,indent=2),
                       'oil_cooler_case.json','application/json')
    return r


# --------------------- MISSIONS / ENGINEERING FEEDBACK ---------------------
def minimum_flow(base,target):
    """Monotone bisection over a stated design interval, returns None if infeasible."""
    lo,hi=.02,.60
    if solve(replace(base,coolant_flow=hi))['oil_out']>target:
        return None
    if solve(replace(base,coolant_flow=lo))['oil_out']<=target:
        return lo
    for _ in range(60):
        mid=(lo+hi)/2
        if solve(replace(base,coolant_flow=mid))['oil_out']<=target: hi=mid
        else: lo=mid
    return hi


DEFAULTS=asdict(Inputs())

def reset_controls():
    for key,val in DEFAULTS.items(): st.session_state[key]=val
    st.session_state['equipment_on']=True
    st.session_state['animate']=True
    st.session_state['oil_limit']=105.
    st.session_state['coolant_limit']=110.


def main():
    st.set_page_config(page_title='Engine Oil Cooler Lab',page_icon='🏎️',layout='wide')
    st.markdown("""
    <style>
        .stApp {
            background: #210606;
        }

        h1, h2, h3 {
            color: #FFC72C;
        }

        [data-testid="stSidebar"] {
            background: #500D0D;
        }

        [data-testid="stMetric"] {
            background: #680F0F;
            border: 1px solid #FFC72C;
            border-radius: 12px;
            padding: 14px;
        }

        [data-testid="stMetricValue"] {
            color: #FFC72C;
        }
    </style>
    """, unsafe_allow_html=True)
    for key,val in DEFAULTS.items(): st.session_state.setdefault(key,val)
    st.session_state.setdefault('cases',[])
    st.title('🏎️ Engine Oil Cooler Lab')
    st.caption('An interactive SSSF thermodynamics laboratory • oil / coolant • constant-property liquid model')
    with st.sidebar:
        page=st.radio('Main menu',['Home','Free play','Mission mode','Compare cases','Five investigations','Validation','Theory & report guide'])
        st.button('Reset operating controls',on_click=reset_controls)
        st.subheader('Operating conditions')
        st.selectbox('Flow arrangement',['Counterflow','Parallel flow'],key='arrangement')
        st.slider('Oil inlet (°C)',80.,160.,step=1.,key='oil_in')
        st.slider('Coolant inlet (°C)',20.,110.,step=1.,key='coolant_in')
        st.slider('Oil mass flow (kg/s)',.03,.40,step=.01,key='oil_flow')
        st.slider('Coolant mass flow (kg/s)',.02,.60,step=.01,key='coolant_flow')
        st.slider('UA (W/K)',0.,1500.,step=10.,key='ua')
        with st.expander('Properties and limits'):
            st.number_input('Oil cp (J/kg·K)',min_value=1000.,max_value=5000.,step=50.,key='cp_oil')
            st.number_input('Coolant cp (J/kg·K)',min_value=1000.,max_value=5000.,step=50.,key='cp_coolant')
            st.number_input('Oil pressure (kPa absolute)',min_value=100.,max_value=1000.,step=10.,key='oil_pressure')
            st.number_input('Coolant pressure (kPa absolute)',min_value=100.,max_value=1000.,step=10.,key='coolant_pressure')
            st.number_input('Oil outlet target (°C)',80.,150.,105.,key='oil_limit')
            st.number_input('Coolant outlet limit (°C)',70.,140.,110.,key='coolant_limit')
        st.checkbox('Equipment running',value=True,key='equipment_on')
        st.checkbox('Animate flow (uncheck to pause motion)',value=True,key='animate')
        st.caption('Default cp values are illustrative, not certified properties of a specific oil or glycol mixture. Fixed UA does not include flow-dependent convection or fouling.')
    p=Inputs(**{key:st.session_state[key] for key in DEFAULTS})
    if page=='Home':
        st.subheader('Operate an oil cooler. Explain the consequences.')
        st.write('Hot engine oil and a separate coolant stream exchange energy through a wall. Explore operating conditions, solve cooling missions, compare cases, and collect five investigations for your technical report.')
        st.info('Start with Free play. Mission mode uses its own fixed scenario so targets remain meaningful. Other pages use the sidebar operating conditions.')
        st.markdown('''1. Choose **Free play**, adjust controls, and inspect the energy balance.
2. Save at least two cases and open **Compare cases**.
3. Complete **Mission mode** and capture screenshots.
4. Export **Five investigations** and **Validation** evidence.
5. Use **Theory & report guide** to prepare your own interpretation and report.''')
        st.warning('This is a steady oil-cooler model. The engine sets oil inlet conditions and a radiator sets coolant inlet conditions; those components are outside the modeled boundary. Temperature histories and full engine warmup require a transient model.')
        return
    if page=='Mission mode':
        mission_page()
        return
    if page=='Validation':
        st.subheader('Quantitative validation')
        table=validation_table()
        st.success(f"{int(table['Pass'].sum())}/{len(table)} benchmark checks passed.") if table['Pass'].all() else st.error('One or more checks failed.')
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.download_button('Download validation evidence',table.to_csv(index=False),'validation.csv','text/csv')
        st.write('The RK4 reference independently solves spatial energy equations with counterflow boundary shooting. Comparing 20, 100, and 400 cells tests numerical refinement. The production model is closed form and has no time-step setting.')
        return
    if page=='Theory & report guide':
        theory_page()
        return
    try: solve(p)
    except ValueError as exc:
        st.error(str(exc)); st.info('Adjust sidebar inputs to restore a valid cooling case.'); return
    if page=='Free play':
        if not st.session_state.equipment_on:
            st.info('Equipment stopped. Turn on Equipment running to calculate a steady operating point. Zero-flow/stagnant thermal behavior is outside this SSSF model.'); return
        st.subheader('Free play')
        r=show_results(p,st.session_state.animate)
        name=st.text_input('Case name',value=f'Case {len(st.session_state.cases)+1}')
        if st.button('Save case for comparison'):
            if len(st.session_state.cases)>=20: st.warning('20-case session limit reached. Clear saved cases in Compare cases.')
            else:
                st.session_state.cases.append({'name':name or 'Unnamed case','inputs':asdict(p),'results':r})
                st.success('Case saved in this session. Export cases to keep them after the session ends.')
    elif page=='Compare cases':
        st.subheader('Compare saved operating cases')
        if st.button('Clear saved cases'): st.session_state.cases=[]
        cases=st.session_state.cases
        if len(cases)<2:
            st.info('Save at least two operating cases in Free play.'); return
        selected=st.multiselect('Cases',list(range(len(cases))),default=list(range(min(2,len(cases)))),
                                format_func=lambda i:f"{i+1}: {cases[i]['name']}")
        if not selected: return
        records=[]
        for i in selected:
            c=cases[i]
            records.append({'Case':f"{i+1}: {c['name']}",**c['inputs'],**c['results']})
        df=pd.DataFrame(records)
        st.dataframe(df.set_index('Case').T,use_container_width=True)
        fig=go.Figure()
        for i in selected:
            c=cases[i]; profile=profiles(Inputs(**c['inputs']))
            for fluid in ('Oil (°C)','Coolant (°C)'):
                fig.add_scatter(x=profile.iloc[:,0],y=profile[fluid],name=f"{i+1}: {c['name']} — {fluid}")
        fig.update_layout(xaxis_title='Area fraction along oil flow',yaxis_title='Temperature (°C)')
        st.plotly_chart(fig,use_container_width=True)
        st.download_button('Download comparison CSV',df.to_csv(index=False),'comparison.csv','text/csv')
        st.download_button('Export all saved cases',json.dumps(cases,indent=2),'saved_cases.json','application/json')
        st.caption('Mass accumulation and shaft work are zero in every case. Volume is not a state variable in this model. See the input pressure fields and all four temperatures in the table.')
    elif page=='Five investigations':
        investigation_page(p)


def mission_page():
    st.subheader('Mission mode')
    name=st.selectbox('Choose mission',['Minimum coolant flow','Recover a degraded cooler','Reach a cooling duty'])
    base=Inputs()
    st.caption('Mission scenario: oil 130 °C, coolant 75 °C; oil flow 0.15 kg/s; cp values 2100 / 3600 J/(kg·K); counterflow. Sidebar inputs do not alter missions.')
    if name=='Minimum coolant flow':
        target=100.
        flow=st.slider('Mission coolant flow (kg/s)',.02,.60,.20,.001,key='mflow')
        p=replace(base,coolant_flow=flow)
        optimum=minimum_flow(base,target)
        st.write('Hold oil outlet at or below 100 °C using the least coolant. UA is fixed at 300 W/K.')
        r=show_results(p,st.session_state.animate)
        if r['oil_out']<=target:
            st.success('Temperature target achieved.')
            st.metric('Flow above theoretical minimum',f'{max(0,flow/optimum-1)*100:.2f}%')
        else: st.warning(f"Oil outlet is {r['oil_out']-target:.2f} °C above the target.")
        with st.expander('Engineering reference solution'):
            st.write(f'Minimum flow in the allowed interval: {optimum:.5f} kg/s. Found by bisection; no pumping-power claim is made without a hydraulic model.')
    elif name=='Recover a degraded cooler':
        st.write('A degraded cooler has UA = 100 W/K. Restore cooling to oil outlet ≤ 100 °C while keeping UA as small as possible. Coolant flow is fixed at 0.20 kg/s.')
        ua=st.slider('Restored UA (W/K)',100.,600.,100.,5.,key='mua')
        p=replace(base,ua=ua); r=show_results(p,st.session_state.animate)
        lo,hi=100.,600.
        for _ in range(50):
            mid=(lo+hi)/2
            if solve(replace(base,ua=mid))['oil_out']<=100: hi=mid
            else: lo=mid
        if r['oil_out']<=100:
            st.success(f'Target achieved. UA is {max(0,ua/hi-1)*100:.1f}% above the minimum required.')
        else: st.warning('More heat-transfer conductance is needed.')
        st.caption('This represents restored conductance, not a detailed deposit or fouling-resistance model.')
    else:
        st.write('Transfer at least 10 kW while keeping coolant outlet ≤ 100 °C. UA is fixed at 300 W/K. Adjust coolant flow.')
        flow=st.slider('Duty mission coolant flow (kg/s)',.02,.60,.10,.005,key='mduty')
        p=replace(base,coolant_flow=flow); r=show_results(p,st.session_state.animate)
        duty_ok=r['q']>=10000; limit_ok=r['coolant_out']<=100
        st.write(f"Cooling duty: {'PASS' if duty_ok else 'FAIL'} • Coolant temperature: {'PASS' if limit_ok else 'FAIL'}")
        if duty_ok and limit_ok: st.success('Both engineering constraints achieved.')
        else: st.warning('Adjust flow to satisfy both constraints.')
    evidence={'mission':name,'inputs':asdict(p),'results':r}
    st.download_button('Download mission evidence',json.dumps(evidence,indent=2),'mission_evidence.json','application/json')


def investigation_page(p):
    st.subheader('Five controlled investigations')
    st.write('Each investigation changes one variable from the current sidebar baseline. Investigation 5 compares both arrangements over the same UA range. Curves are steady operating points, not time histories.')
    data=investigations(p)
    explanations=[
        'As coolant flow rises, the coolant temperature rise typically falls and oil cooling improves toward a fixed-UA limit.',
        'Increasing oil flow generally reduces the temperature drop per kilogram of oil. Total cooling duty and outlet temperature are different measures.',
        'Warmer inlet coolant reduces the driving temperature difference and cooling duty.',
        'Increasing UA increases duty with diminishing returns as effectiveness approaches its arrangement-dependent limit.',
        'For the same inputs, counterflow transfers at least as much heat as parallel flow. Parallel-flow effectiveness is limited to 1/(1+Cr) as UA grows.']
    memory=io.BytesIO()
    with zipfile.ZipFile(memory,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('baseline.json',json.dumps(asdict(p),indent=2))
        for (name,(key,df)),explanation in zip(data.items(),explanations):
            with st.expander(name.replace('_',' ').title(),expanded=True):
                st.write(explanation)
                y=st.selectbox('Plot result',['oil_out','coolant_out','q','effectiveness'],key=name)
                fig=go.Figure()
                for arr,group in df.groupby('arrangement',sort=False):
                    fig.add_scatter(x=group[key],y=group[y],name=arr,mode='lines')
                labels={'coolant_flow':'Coolant flow (kg/s)','oil_flow':'Oil flow (kg/s)',
                        'coolant_in':'Coolant inlet (°C)','ua':'UA (W/K)',
                        'oil_out':'Oil outlet (°C)','coolant_out':'Coolant outlet (°C)',
                        'q':'Heat transfer (W)','effectiveness':'Effectiveness (fraction)'}
                fig.update_layout(xaxis_title=labels[key],yaxis_title=labels[y],height=300)
                st.plotly_chart(fig,use_container_width=True)
                st.download_button('Download investigation CSV',df.to_csv(index=False),name+'.csv','text/csv',key='dl'+name)
                z.writestr(name+'.csv',df.to_csv(index=False))
                z.writestr(name+'.html',fig.to_html(include_plotlyjs=True,full_html=True))
    st.download_button('Download all investigations and interactive graphs',memory.getvalue(),'five_investigations.zip','application/zip')


def theory_page():
    st.subheader('Model, equations, and report guide')
    st.markdown('''**Control volume:** the complete oil-to-coolant exchanger, with two inlets and two outlets. No mixing, storage, shaft work, external heat loss, or significant changes in kinetic/potential energy.

**Single-phase liquid approximation:** cp is constant for each stream. The default values are teaching assumptions. Pressure is an input displayed unchanged across each passage. This app does not calculate pressure drop, pumping power, boiling limits, oil viscosity, or a real engine's safe operating envelope.

**Fixed conductance:** UA is specified independently of flow. Heat-transfer coefficients do change with flow in real equipment; this model isolates heat-capacity effects.

**Steady operation:** every input change produces a new steady case. Animation indicates flow direction, not fluid residence time or a transient solution. Stopping equipment suppresses steady-flow results; it does not simulate stagnant fluid cooling.''')
    st.latex(r'C_o=\dot m_o c_{p,o},\quad C_c=\dot m_c c_{p,c},\quad C_r=C_{\min}/C_{\max},\quad NTU=UA/C_{\min}')
    st.latex(r'\varepsilon_{counter}=\frac{1-e^{-NTU(1-C_r)}}{1-C_re^{-NTU(1-C_r)}};\quad C_r=1:\ \varepsilon=\frac{NTU}{1+NTU}')
    st.latex(r'\varepsilon_{parallel}=\frac{1-e^{-NTU(1+C_r)}}{1+C_r}')
    st.latex(r'\dot Q=\varepsilon C_{\min}(T_{o,in}-T_{c,in})')
    st.latex(r'T_{o,out}=T_{o,in}-\dot Q/C_o,\qquad T_{c,out}=T_{c,in}+\dot Q/C_c')
    st.latex(r'\dot S_{gen}=C_o\ln(T_{o,out,K}/T_{o,in,K})+C_c\ln(T_{c,out,K}/T_{c,in,K})\geq0')
    st.caption('Temperature differences may use Celsius or kelvin; logarithms require kelvin. Q is internal exchange, so net heat crossing the complete external boundary is zero.')
    st.markdown('''**Prepare your ≥4-page technical report:**
1. Problem statement and the instructor-approved scope.
2. System description, boundary, assumptions, equations, and units.
3. Closed-form method and independent RK4 validation with refinement evidence.
4. Results from five investigations, graphs, and comparisons of at least two operating cases.
5. Interpretation: trends, diminishing returns, capacity rates, limitations, and mission performance.
6. Quantitative mass/energy checks and benchmark errors.
7. Interface and mission screenshots; commented source code; short demo if required.

The app exports evidence but cannot replace your engineering interpretation, screenshots of your own operation, or instructor approval.

**References**
- [ASHRAE Handbook — Heat Transfer, effectiveness–NTU relationships](https://handbook.ashrae.org/handbooks/F25/SI/f25_ch04/f25_ch04_si.aspx)
- [MIT — A Heat Transfer Textbook](https://ahtt.mit.edu/)
- [Streamlit documentation](https://docs.streamlit.io/)''')


if __name__=='__main__':
    main()
