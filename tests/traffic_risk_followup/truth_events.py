"""First approach arrival and edge crossing events; diagnostic truth only."""
import numpy as np

class Events:
    def __init__(self,lanes):
        self.lanes=dict(lanes);self.ids=sorted(lanes);self.index={l:i for i,l in enumerate(self.ids)}
        self.previous={};self.entry={};self.reached=set();self.pairs=[];self.pair_edges=[]
        self.excluded_teleports=0;self.unmatched_arrivals=0;self.disappeared=0
    def advance(self,now,positions,roads,teleports,edge_state):
        arrival=np.zeros(len(self.ids),np.int32);discharge=arrival.copy()
        for v,(lane,pos) in self.previous.items():
            edge=self.lanes[lane][0]
            if v in teleports:
                self.excluded_teleports+=1;self.entry.pop(v,None);self.reached.discard(v)
            elif roads.get(v)!=edge:
                if v in roads:discharge[self.index[lane]]+=1
                else:self.disappeared+=1
                self.entry.pop(v,None);self.reached.discard(v)
        for v,(lane,pos) in positions.items():
            edge,length,speed=self.lanes[lane]
            old=self.previous.get(v)
            if old is None or self.lanes[old[0]][0]!=edge:
                q,occ=edge_state.get(edge,(0.,0.))
                self.entry[v]=(float(now),length/max(speed,.1),max(0.,length-50.)/max(speed,.1),float(q),float(occ))
                self.reached.discard(v)
            if length-pos<=50. and v not in self.reached and v not in teleports:
                arrival[self.index[lane]]+=1;self.reached.add(v)
                entry=self.entry.pop(v,None)
                if entry is None:self.unmatched_arrivals+=1
                else:
                    self.pairs.append([entry[0],float(now),*entry[1:]]);self.pair_edges.append(edge)
        self.previous=dict(positions)
        return arrival,discharge
