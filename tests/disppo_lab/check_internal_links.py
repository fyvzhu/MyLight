"""Topology regression for SUMO secondary internal roads, with no model updates."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from lab_traffic import complete_internal_owners
from lab_common import ROOT, HERE, write


def check():
    net=ROOT/'maps/grid_network_5_5/grid_network_5_5.net.xml';root=ET.parse(net).getroot()
    tls=list(json.loads((ROOT/'maps/grid_network_5_5/grid_network_5_5_config.json').read_text()))
    index={t:i for i,t in enumerate(tls)}
    lane_edge={l.attrib['id']:e.attrib['id'] for e in root.findall('edge') for l in e.findall('lane')}
    initial={lane_edge[c.attrib['via']]:index[c.attrib['tl']] for c in root.findall('connection')
             if c.attrib.get('tl') in index and c.attrib.get('via') in lane_edge}
    external={e.attrib['id']:index[e.attrib['to']] if e.attrib.get('to') in index else index[e.attrib['from']]
              for e in root.findall('edge') if e.attrib.get('to') in index or e.attrib.get('from') in index}
    fixed=complete_internal_owners(net,tls,initial,external)
    internal={e.attrib['id'] for e in root.findall('edge') if e.attrib.get('function')=='internal'}
    assert ':nt22_12' not in initial
    assert fixed[':nt22_12']==index['nt22']
    assert internal<=fixed.keys(),sorted(internal-fixed.keys())
    assert all(fixed[e]==i for e,i in initial.items()),'Existing primary-link ownership changed'
    value=dict(status='passed',old_controlled_via_edges=len(initial),all_internal_edges=len(internal),
               all_internal_edges_mapped=True,secondary_nt22_12_owner='nt22',
               original_primary_owners_preserved=True,ppo_updates=0)
    write(HERE/'results/internal_links_static.json',value);print(json.dumps(value,indent=2))


if __name__=='__main__':check()
