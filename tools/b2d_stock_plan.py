"""Freeze a route per 0.0.4 class before inspecting any live results."""
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/b2d-stock'
XML=ROOT/'logs/b2d-coverage/official-c10a3a91/bench2drive_0.0.4_val.xml'
TOWNS=('Town01','Town02','Town04','Town10HD','Town12')
SOURCE=ROOT/'logs/fleet/routes-1200.csv'


def freeze():
    from carla_lite.b2d_map_assets import coverage,load_route_assets
    coverage()
    cases={r.attrib['id']:(r.attrib['town'],r.find('scenarios/scenario').attrib['type'])
           for r in ET.parse(XML).iter('route')}
    classes={s for t,s in cases.values()}
    assert len(cases)==220 and len(classes)==44
    rows=list(csv.DictReader(SOURCE.open(encoding='utf-8-sig')))
    assert len(rows)==220 and all(cases[r['id']]==(r['town'],r['scenario']) for r in rows)
    def rank(r):
        return (TOWNS.index(r['town']), not r['first_light_brake'], int(r['max_live']),
                int(r['id']))
    selected=[min((r for r in rows if r['scenario']==name and r['town'] in TOWNS and r['trigger']),
                  key=rank) for name in sorted(classes)]
    plan=[]
    for r in sorted(selected,key=rank):
        a=load_route_assets(r['id'])
        assert a.cooked_folder and a.town==r['town']
        plan.append(dict(id=a.id,town=a.town,scenario=r['scenario'],prior_trigger=int(r['trigger']),
                         prior_steps=int(r['steps']),prior_outcome=r['outcome'],max_live=int(r['max_live']),
                         xodr=a.summary['xodr_sha256'],light_ids=sorted({str(x['id']) for x in a.anchors['lights']}),
                         route_sha256=hashlib.sha256(a.route.tobytes()).hexdigest(),
                         pose=a.route[0,:4].tolist(),route=a.route[:,:4].tolist()))
    target=OUT/'plan.json'
    OUT.mkdir(exist_ok=True,parents=True)
    obj=dict(xml=hashlib.sha256(XML.read_bytes()).hexdigest(),routes=plan,
             selection='Triggered offline, then preferred installed small towns, light braking, lower peak fleet, stable route ID.')
    if target.exists() and json.loads(target.read_text())!=obj:
        raise ValueError('The existing selection is frozen')
    target.write_text(json.dumps(obj,allow_nan=False))
    with (OUT/'plan.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(plan[0])[:7],extrasaction='ignore')
        w.writeheader()
        w.writerows(plan)
    for t in TOWNS:
        print(t,[i['id'] for i in plan if i['town']==t])


if __name__=='__main__':
    freeze()
