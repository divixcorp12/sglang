"""Planning scenarios only. No simulated family is counted as evidence."""
import math
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm,rankdata,binom

from razor_size import AUDIT,DOMAINS,load,data,read,atomic,protected,require

GRID = (65,130,260,520,1040,2080,4160,8320,16640,33280,66560,133120)
R = 200


def planning(n,point,se,critical,power=.8):
    if point>=0:
        return None
    return max(n,math.ceil(n*((critical+norm.ppf(power))*se/point)**2))


def development(out,root,front):
    counts = {}
    for r in read(out/"quality1/direct-18.json")["records"]:
        counts.setdefault(r["domain"],set()).add(r["family"])
    result = {}
    for group,layers in [("18",[18]),("1",[1]),("all",AUDIT)]:
        cells = {}
        for d in DOMAINS:
            n = len(counts[d])
            rows = []
            for l in layers:
                k = front["frontier"]["1.01"]["observed"]["layers"][str(l)]["key"]
                for ref,r in front["details"][str(l)][k]["domains"][d]["controls"].items():
                    b = r["limits"]["1.01"]
                    require(b["valid"],"uninformative control")
                    c = front["critical"]
                    rows.append(dict(layer=l,ref=ref,margin=-b["point"],se=b["se"],
                        now=b["upper"],width=planning(n,b["point"],b["se"],c,.5),
                        power80=planning(n,b["point"],b["se"],c),
                        joint80=planning(n,b["point"],b["se"],c,1-.2/(35*len(layers))),
                        pointwise=planning(n,b["point"],b["se"],1.645)))
            cells[d] = dict(n=n,contrasts=rows)
        result[group] = cells
    atomic(root/"development.json",result)


def support(hits,counts,ids):
    n = len(hits)
    result = []
    for j in ids:
        p = hits[:,j].mean()
        rate = counts[:,j].mean()
        target = None
        if p:
            lo,hi = 29,math.ceil(200/p)
            while hi-lo>1:
                mid = (lo+hi)//2
                if binom.cdf(29,mid,p)<.05/(3*52*7):
                    hi = mid
                else:
                    lo = mid
            target = max(hi,math.ceil(100/rate))
        result.append(dict(id=j,histories=int(hits[:,j].sum()),tokens=int(counts[:,j].sum()),target=target))
    return result


def scenario(args):
    out,root,l,rows,paths,mix,spec = args
    stats = data(out,paths,l)
    family = sorted({r["family"] for r in rows})
    F = len(family)
    groups = []
    coverage = {}
    for d in DOMAINS:
        ids = sorted({r["family"] for r in rows if r["domain"]==d})
        index = [family.index(f) for f in ids]
        cost = np.zeros((len(ids),384))
        counts = np.zeros_like(cost)
        energy = np.zeros(len(ids))
        for r in rows:
            if r["domain"]==d:
                i = ids.index(r["family"])
                a = stats[r["id"]]
                energy[i] += a["energy"]
                cost[i] += a["a"].numpy()
                counts[i] += a["counts"].numpy()
        coverage[d] = support(counts>0,counts,spec["ids"])
        groups.append((index,cost,counts,energy))
    weights = np.array([mix[d] for d in DOMAINS],float)
    weights /= weights.sum()
    curve = {}
    for n in GRID:
        rng = np.random.default_rng(913+n)
        B = 3*R
        draws = rng.multinomial(n,np.full(F,1/F),size=B)
        valid = np.ones(B,bool)
        scores = np.zeros((B,384))
        hits = np.zeros_like(scores)
        families = np.zeros_like(scores)
        upper = []
        excluded = np.zeros_like(scores,dtype=bool)
        target_support = np.ones(B,bool)
        for w,(idx,a,c,e) in zip(weights,groups):
            b = draws[:,idx].astype(float)
            energy = b@e
            valid &= energy>0
            denominator = np.maximum(energy,1e-20)[:,None]
            values = b@a
            mean = values/denominator
            scores += w*mean
            var = b@(a*a)-2*mean*(b@(a*e[:,None]))+mean**2*(b@(e*e))[:,None]
            high = mean+1.645*np.sqrt(np.maximum(var,0))/denominator
            tokens,seen = b@c,b@(c>0)
            low = (tokens<100)|(seen<30)
            target_support &= ~low[:,spec["ids"]].any(1)
            high += low*np.quantile(mean,.75,axis=1)[:,None]/np.sqrt(1+seen)
            upper.append(high)
            excluded[np.arange(B)[:,None],np.argsort(-values/np.maximum(tokens,1),kind="stable")[:,:4]]=True
            hits += tokens
            families += seen
        supported = (hits>=100)&(families>=30)
        excluded |= ~supported
        excluded[:,list(protected(l))] = True
        upper = np.stack(upper)
        base = np.zeros((7,B))
        order = []
        for _ in range(8):
            val = upper+base[:,:,None]
            risk = np.einsum("i,ijk->jk",weights,val)+.25*val.max(0)
            risk[excluded] = np.inf
            best = risk.argmin(1)
            excluded[np.arange(B),best] = True
            order.append(best)
            base += upper[:,np.arange(B),best]
        if spec["key"]=="swap7":
            order[6] = order[7]
        mask = np.sort(np.stack(order[:spec["rows"]],axis=1),axis=1).reshape(R,3,-1)
        equal = (mask==mask[:,:1]).all((1,2))
        target = (mask==sorted(spec["ids"])).all((1,2))
        ranks = []
        for i,j in ((0,1),(0,2),(1,2)):
            keep = supported[i::3]&supported[j::3]
            u,v = [rankdata(np.where(keep,scores[t::3],np.nan),axis=1,nan_policy="omit") for t in (i,j)]
            u,v = [np.nan_to_num(x-np.nanmean(x,axis=1)[:,None]) for x in (u,v)]
            ranks.append((u*v).sum(1)/np.sqrt((u*u).sum(1)*(v*v).sum(1)))
        rho = np.min(ranks,axis=0)
        good = valid.reshape(R,3).all(1)
        ok = good&(rho>=.98)
        curve[n] = dict(valid=int(good.sum()),median=float(np.median(rho[good])),
             rank=int(ok.sum()),agreement=int((good&equal).sum()),joint=int((ok&equal).sum()),
             target=int((good&target).sum()),support=int(target_support.reshape(R,3).all(1).sum()),
             joint_events=np.flatnonzero(ok&equal).tolist(),rank_events=np.flatnonzero(ok).tolist())
    atomic(root/f"model-{l}.json",dict(coverage=coverage,curve=curve,reps=R))
    print("model",l,flush=True)


def main(out,root):
    front = read(out/"quality1/screened-frontier.json")
    development(out,root,front)
    rows,paths,mix = load(out)
    specs = front["frontier"]["1.01"]["observed"]["layers"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(scenario,[(out,root,l,rows,paths,mix,specs[str(l)]) for l in AUDIT]))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
