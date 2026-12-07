"""Causal one-period service proxies. No future trajectory/route access."""
from collections import defaultdict,deque
from math import erf,sqrt,exp
import numpy as np

CHANNELS=('served_queue','reliable_arrivals','effective_service','residual_served_demand',
          'competing_demand','receiving_supply','effective_green','arrival_reliability',
          'arrival_spread','predicted_drain','uncertain_arrivals','receiving_deficit')

def effective_green(previous,candidate,period,yellow):
    if not 0<=yellow<period:raise ValueError('Require 0 <= yellow < period')
    return float(period if previous is None or previous==candidate else period-yellow)

def arrival_probability(eta,spread,period):
    if not np.isfinite([eta,spread,period]).all() or spread<=0 or period<=0:raise ValueError('Invalid arrival inputs')
    return float(np.clip(.5*(1+erf((period-max(0.,eta))/(sqrt(2)*spread))),0,1))

class ArrivalMemory:
    def __init__(self,size=40,window=240.):
        self.samples=defaultdict(lambda:deque(maxlen=size));self.window=window
    def add(self,edge,now,duration):
        if not np.isfinite([now,duration]).all() or duration<0:raise ValueError('Invalid matched time')
        if self.samples[edge] and now<self.samples[edge][-1][0]:raise ValueError('Noncausal sample time')
        self.samples[edge].append((float(now),float(duration)))
    def statistics(self,edge,now,freeflow,unresolved_ages):
        rows=list(self.samples.get(edge,[]))
        if any(t>now for t,v in rows):raise ValueError('Future sample cannot enter features')
        values=np.asarray([v for t,v in rows if now-t<=self.window],float)
        median=float(np.median(values)) if len(values) else float(freeflow)
        spread=max(2.,float(np.median(np.abs(values-median)))*1.4826) if len(values) else 15.
        overdue=sum(age>median+spread for age in unresolved_ages)
        reliability=len(values)/(len(values)+8.)*exp(-spread/15.)/(1.+overdue/max(len(values),1))
        return dict(median=median,spread=spread,reliability=float(reliability),matched=len(values),overdue=int(overdue))

def estimate(lanes,outgoing,movements,weights,green,saturation=.5):
    """Equal destination prior; two resource budgets, never route-oracle turns.

    Each incoming lane has saturation*green total service capacity, split across
    its distinct destination lanes; permissive signals scale that fraction.
    All requests sharing an outgoing lane share one receiving-space budget.
    This is a proxy, not an exact traffic-flow/turning/head-of-line simulator.
    """
    if len(movements)!=len(weights) or len(set(movements))!=len(movements):raise ValueError('Unique aligned movements required')
    if green<0 or saturation<=0 or not np.isfinite(weights).all() or np.any(np.asarray(weights)<0):raise ValueError('Invalid service parameters')
    destinations=defaultdict(set)
    for il,ol in movements:destinations[il].add(ol)
    requests=[];fractions=defaultdict(float)
    for (il,ol),weight in zip(movements,weights):
        if il not in lanes or ol not in outgoing:raise ValueError('Missing physical lane')
        fraction=float(np.clip(weight,0,1))/len(destinations[il]);fractions[il]+=fraction
        info=lanes[il];demand=info['queue']+info['reliability']*info['arrivals']
        requests.append((il,ol,min(demand,saturation*green)*fraction))
    totals=defaultdict(float)
    for il,ol,value in requests:totals[ol]+=value
    supplies={ol:max(0.,outgoing[ol]['space'])+max(0.,outgoing[ol]['drain']) for ol in totals}
    passed=sum(value*min(1.,supplies[ol]/max(totals[ol],1e-12)) for il,ol,value in requests)
    queue=sum(lanes[l]['queue']*f for l,f in fractions.items())
    arrivals=sum(lanes[l]['arrivals']*lanes[l]['reliability']*f for l,f in fractions.items())
    demand=queue+arrivals
    competition=sum((v['queue']+v['arrivals']*v['reliability'])*(1-fractions.get(l,0.)) for l,v in lanes.items())
    served=max(sum(fractions.values()),1e-12)
    return dict(queue=queue,arrivals=arrivals,demand=demand,service=passed,residual=max(0.,demand-passed),
        competition=competition,supply=sum(supplies[ol] for ol in totals if totals[ol]>0),green=green,
        reliability=sum(lanes[l]['reliability']*f for l,f in fractions.items())/served,
        spread=sum(lanes[l]['spread']*f for l,f in fractions.items())/served,
        drain=sum(outgoing[ol]['drain'] for ol in totals if totals[ol]>0),
        uncertain_arrivals=sum(lanes[l]['arrivals']*(1-lanes[l]['reliability'])*f for l,f in fractions.items()),
        receiving_deficit=sum(max(0.,totals[ol]-supplies[ol]) for ol in totals))

def context(row,period=15.):
    values=[row['queue']/10.,row['arrivals']/10.,row['service']/10.,row['residual']/10.,
        row['competition']/10.,row['supply']/10.,row['green']/period,row['reliability'],row['spread']/60.,
        row['drain']/10.,row['uncertain_arrivals']/10.,row['receiving_deficit']/10.]
    if not np.isfinite(values).all():raise ValueError('Nonfinite service features')
    return np.clip(values,0,10).astype(np.float32)
