"""Small headless example. Uses original physics; no policy, camera or training."""
import argparse
import os
from pathlib import Path
import sys

import psutil


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",default="cpu",choices=("cpu","cuda:0"))
    cli.add_argument("--steps",type=int,default=8)
    cli.add_argument("--vectors-only",action="store_true")
    cli.add_argument("--select",nargs="+",metavar="NAME_OR_ID",
                     help="Select BEV planes in order, e.g. --select route vehicle 84")
    args=cli.parse_args()
    if not 1<=args.steps<=1000:cli.error("Choose 1 to 1000 steps")
    p=psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 10)
    affinity=p.cpu_affinity()[:2]
    p.cpu_affinity(affinity)
    if psutil.virtual_memory().available < (8 if args.device!="cpu" else 7)*2**30:
        raise MemoryError("Insufficient spare RAM for this small example")
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key]="1"
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
    import numpy as np
    from carla_lite import make_mini
    from carla_lite.decision import EGO_FIELDS, ROUTE_FIELDS, ACTOR_FIELDS
    routes=["24721","4104"]
    channels = [int(k) if k.isdecimal() else k for k in args.select] if args.select else 88
    with make_mini(routes,device=args.device,workers=len(affinity),channels=channels,
                   size=0 if args.vectors_only else 128) as sim:
        obs=sim.reset()
        print("BEV",tuple(obs["bev"].shape),list(zip(sim.channel_ids,sim.channels)))
        print("Ego, plan, dynamic features", EGO_FIELDS,ROUTE_FIELDS,ACTOR_FIELDS)
        print("Sections and connections",tuple(sim.topology["sections"].shape),
              tuple(sim.topology["edges"].shape))
        print("Signals",[(i.route_id,len(i.lights),len(i.signs)) for i in sim.signals])
        # The decision model can replace these fixed test inputs.
        u=np.array([[0,.40,0],[0,.25,0]],np.float32)
        for _ in range(args.steps):
            obs,done,info=sim.step(u)
            if done.any():
                print("Terminal events",[d["hits"] or d["reason"] for d in sim.details()])
                break
        # Reading the CPU shared frame avoids transferring BEV back to the host.
        for i,signals in enumerate(sim.signals):
            phases=signals.phases(sim.pool.view,env=i)
            print(routes[i],"frame",int(info["frame"][i]),"position",sim.pool.view["state"][i,:3],
                  "speed limit m/s",float(info["limit"][i]),"objects and lights",int(info["count"][i]),
                  "OpenDRIVE lights",[(r.id,int(phase)) for r,phase in zip(signals.lights,phases)])
        if done.any():
            obs=sim.reset(mask=done)  # terminal rows only; others keep history
        if args.device!="cpu":
            import torch
            torch.cuda.synchronize(args.device)


if __name__=="__main__":main()
