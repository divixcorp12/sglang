"""CPU-only score-stability study on the frozen fit set. The plan is frozen before any outcome is read."""
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from razor_confidence import DOMAINS
from razor_size import AUDIT, atomic, data, digest, load, partitions, protected, read, require, revision

METHODS = ("base","cap","shrink","both")
CAP = 2
PICKS = 8
REPLAYS = ("quality1","budget1","equiv1","control1","repaircontrol1")
PAIRS = list(itertools.combinations("ABC",2))


def mixture(mix):
    w = np.array([mix[d] for d in DOMAINS],float)
    return w/w.sum()


def shrinkage(cost,tokens):
    # Jackknife over the families that route to an expert. One family is no variance evidence,
    # so that expert takes the domain's cost per token.
    seen = tokens>0
    n = seen.sum(0)
    total,count = cost.sum(0),tokens.sum(0)
    rest = count-tokens
    ok = n>=2
    lam = np.zeros(cost.shape[1])
    if not ok.any():
        return lam
    live = seen&(rest>0)
    loo = np.where(live,(total-cost)/np.where(live,rest,1),np.nan)[:,ok]
    var = (n[ok]-1)/n[ok]*np.nansum((loo-np.nanmean(loo,0))**2,0)
    spread = max(0.,float(np.var(total[ok]/count[ok])-var.mean()))
    known = var+spread>0
    lam[ok] = np.where(known,spread/np.where(known,var+spread,1),1.)
    return lam


def fit(cost,energy,tokens,method):
    energy = np.asarray(energy,float)
    weight = np.minimum(1,CAP*np.median(energy)/energy) if method in ("cap","both") else np.ones(len(energy))
    cost,tokens,energy = cost*weight[:,None],tokens*weight[:,None],energy*weight
    # A list of Python floats keeps the compensated sum razor_confidence.choose gets from its tuples.
    total,norm = np.sum(cost,axis=0),sum(energy.tolist())
    if method in ("base","cap"):
        return total/norm,weight,None
    lam = shrinkage(cost,tokens)
    return blend(total,tokens.sum(0),norm,lam),weight,lam


def blend(total,count,norm,lam):
    own = np.divide(total,count,out=np.zeros_like(total),where=count>0)
    everything = count.sum(-1,keepdims=True)
    prior = np.divide(total.sum(-1,keepdims=True),everything,out=np.zeros_like(everything),where=everything>0)
    return count*(lam*own+(1-lam)*prior)/norm


def estimate(cost,energy,tokens,method):
    return fit(cost,energy,tokens,method)[:2]


def units(rows,stats):
    table = {}
    for d in DOMAINS:
        bucket = {}
        for row in rows:
            if row["domain"]!=d:
                continue
            rec = stats[row["id"]]
            require(rec["n"]==row["scored"],"score drift")
            unit = bucket.setdefault(row["family"],[np.zeros(384),0.,np.zeros(384)])
            unit[0] += rec["a"].numpy()
            unit[1] += rec["energy"]
            unit[2] += rec["counts"].numpy()
        require(bucket,"empty domain "+d)
        cost,energy,tokens = zip(*bucket.values())
        table[d] = dict(families=list(bucket),cost=np.array(cost),energy=np.array(energy),tokens=np.array(tokens))
    return table


def score(table,mix,method,keep=None):
    w = mixture(mix)
    scores,hits,families = np.zeros(384),np.zeros(384),np.zeros(384)
    for i,d in enumerate(DOMAINS):
        u = table[d]
        idx = [k for k,f in enumerate(u["families"]) if keep is None or f in keep]
        require(idx,"empty domain "+d)
        scores += w[i]*estimate(u["cost"][idx],u["energy"][idx],u["tokens"][idx],method)[0]
        hits += u["tokens"][idx].sum(0)
        families += (u["tokens"][idx]>0).sum(0)
    return scores,(hits>=100)&(families>=30)


def select(rows,stats,mix,seed,method="base",*,excluded=()):
    # razor_confidence.choose with one method's family weights and rates. "base" reproduces it exactly.
    rng = np.random.default_rng(seed)
    n = len(DOMAINS)
    a = np.zeros((n,384))
    upper = np.zeros_like(a)
    b = np.zeros((n,384,384))
    guarded = np.zeros(384,bool)
    hits = np.zeros(384)
    families = np.zeros(384)
    weak = np.zeros(384,bool)
    table = units(rows,stats)
    for i,d in enumerate(DOMAINS):
        u = table[d]
        a[i],weight,lam = fit(u["cost"],u["energy"],u["tokens"],method)
        scale = dict(zip(u["families"],weight))
        pair_counts = np.zeros((384,384))
        pair_families = np.zeros_like(pair_counts)
        edges = {}
        for row in rows:
            if row["domain"]!=d:
                continue
            rec = stats[row["id"]]
            x,y = rec["edges"].numpy()
            b[i,x,y] += scale[row["family"]]*rec["b"].numpy()
            pair_counts[x,y] += rec["support"].numpy()
            edges.setdefault(row["family"],set()).update((x*384+y).tolist())
        for edge in edges.values():
            pair_families.ravel()[list(edge)] += 1
        b[i][(pair_counts<100)|(pair_families<30)] = 0
        cost,energy,tokens = u["cost"]*weight[:,None],u["energy"]*weight,u["tokens"]*weight[:,None]
        b[i] /= sum(energy.tolist())
        draws = rng.multinomial(len(cost),np.full(len(cost),1/len(cost)),size=1000)
        boot = (draws@cost)/(draws@energy)[:,None] if lam is None else \
            blend(draws@cost,draws@tokens,(draws@energy)[:,None],lam)
        upper[i] = np.maximum(a[i],np.quantile(boot,.95,axis=0))
        count,seen = u["tokens"].sum(0),(u["tokens"]>0).sum(0)
        low = (count<100)|(seen<30)
        upper[i,low] += np.quantile(a[i],.75)/np.sqrt(1+seen[low])
        weak |= low
        hits += count
        families += seen
        conditional = np.sum(u["cost"],axis=0)/np.maximum(count,1)
        guarded[np.argsort(-conditional,kind="stable")[:4]] = True
    guarded[list(excluded)] = True
    eligible = (hits>=100)&(families>=30)&~guarded
    w = mixture(mix)
    chosen = []
    costs = upper.copy()
    base = np.zeros(n)
    for _ in range(min(10,int(eligible.sum()))):
        values = costs+base[:,None]
        total = w@values+.25*values.max(axis=0)
        total[~eligible] = np.inf
        j = int(total.argmin())
        chosen.append(j)
        eligible[j] = False
        base += costs[:,j]
        costs += b[:,j,:]+b[:,:,j]
    supported = (hits>=100)&(families>=30)
    return dict(order=chosen,supported=int(supported.sum()),protected=int(guarded.sum()),
                weak=[j for j in chosen if weak[j]],scores=(w@a).tolist(),support=supported.tolist(),rate=a,pair=b)


def rho(x,y):
    ok = x[1]&y[1]
    if ok.sum()<3:
        return None
    value = spearmanr(x[0][ok],y[0][ok]).statistic
    return float(value) if np.isfinite(value) else None


def needed(r,target=.98):
    # Spearman-Brown: how many times more data per fold brings fold agreement r to the target.
    if r is None or not 0<r<1:
        return None
    return target/(1-target)*(1-r)/r


def values(rows,stats,masks):
    # Measured cost of each mask per family: its single costs plus every measured pair correction inside it.
    masks = {k:np.asarray(v,int) for k,v in masks.items()}
    table = {}
    for d in DOMAINS:
        bucket = {}
        for row in rows:
            if row["domain"]!=d:
                continue
            rec = stats[row["id"]]
            unit = bucket.setdefault(row["family"],[0.,dict.fromkeys(masks,0.)])
            unit[0] += rec["energy"]
            a,b = rec["a"].numpy(),rec["b"].numpy()
            x,y = rec["edges"].numpy()
            for key,mask in masks.items():
                unit[1][key] += float(a[mask].sum()+b[np.isin(x,mask)&np.isin(y,mask)].sum())
        require(bucket,"empty domain "+d)
        table[d] = dict(energy=np.array([u[0] for u in bucket.values()]),
                        value={k:np.array([u[1][k] for u in bucket.values()]) for k in masks})
    return table


def damage(table,mix,key,draws=None):
    total = 0.
    for w,d in zip(mixture(mix),DOMAINS):
        value,energy = table[d]["value"][key],table[d]["energy"]
        total = total+w*(value.sum()/energy.sum() if draws is None else (draws[d]@value)/(draws[d]@energy))
    return total


def regret(layers,mix,seed,draws=2000,alpha=.0125):
    # Picks are fixed. Held-out families are resampled within fold and domain, shared by layers and methods.
    rng = np.random.default_rng(seed)
    sizes = [{d:len(fold[d]["energy"]) for d in DOMAINS} for fold in layers[0]]
    require(all([{d:len(f[d]["energy"]) for d in DOMAINS} for f in folds]==sizes for folds in layers),"held-out families")
    sample = [{d:rng.multinomial(n,np.full(n,1/n),size=draws) for d,n in s.items()} for s in sizes]

    def cost(folds,key,boot):
        return sum(damage(f,mix,key,sample[i] if boot else None) for i,f in enumerate(folds))
    base = [(cost(f,"base",False),cost(f,"base",True)) for f in layers]
    skipped = [i for i,(point,_) in enumerate(base) if point<=0]
    keep = [i for i in range(len(layers)) if i not in skipped]
    require(keep,"no layer with positive current cost")
    out = {}
    for m in METHODS[1:]:
        point = np.array([cost(layers[i],m,False)/base[i][0]-1 for i in keep])
        boot = np.array([cost(layers[i],m,True)/base[i][1]-1 for i in keep])
        out[m] = dict(mean=float(point.mean()),upper=float(np.quantile(boot.mean(0),1-alpha)),
                      pooled=float(sum(cost(layers[i],m,False) for i in keep)/sum(base[i][0] for i in keep)-1),
                      layers=point.tolist(),skipped=skipped)
    return out


def measured(records,mix):
    w = mixture(mix)
    return {key:float(sum(w[i]*sum(r["loss"][key] for r in records if r["domain"]==d)/
                          sum(r["energy"] for r in records if r["domain"]==d) for i,d in enumerate(DOMAINS)))
            for key in records[0]["loss"]}


def predicted(model,mix,mask):
    w = mixture(mix)
    pairs = sum(model["pair"][:,j,k]+model["pair"][:,k,j] for j,k in itertools.combinations(mask,2))
    return float(w@(model["rate"][:,list(mask)].sum(1)+pairs))


def verdict(plan,families,costs,replay):
    def middle(v):
        return float(np.median([np.inf if x is None else x for x in v]))

    def finite(x):
        return x if np.isfinite(x) else None
    out = {}
    for m in METHODS[1:]:
        stable = middle(families[m])<=plan["halving"]*middle(families["base"])
        cheap = costs[m]["upper"]<=plan["tolerance"]
        ranked = np.mean(replay[m])>=np.mean(replay["base"])-1e-12
        out[m] = dict(stability=bool(stable),cost=bool(cheap),replay=bool(ranked),passed=bool(stable and cheap and ranked),
                      families=finite(middle(families[m])),current=finite(middle(families["base"])),
                      upper=costs[m]["upper"],agreement=float(np.mean(replay[m])),reference=float(np.mean(replay["base"])))
    return out


def freeze(path,plan):
    if not path.exists():
        atomic(path,plan)
    require(read(path)==json.loads(json.dumps(plan)),"plan changed")


def noise(table,mix,folds,seed,draws=500,excluded=()):
    # Where the fold disagreement of the current scores comes from. Nothing here changes a score.
    rng = np.random.default_rng(seed)
    w = mixture(mix)
    pairs = list(itertools.combinations(folds,2))
    fits = {f:score(table,mix,"base",keep) for f,keep in folds.items()}
    pooled,support = score(table,mix,"base")
    shared = np.logical_and.reduce([v[1] for v in fits.values()])
    require(shared.sum()>=3,"shared support")
    var = {}
    for f,keep in folds.items():
        var[f] = np.zeros((len(DOMAINS),384))
        for i,d in enumerate(DOMAINS):
            u = table[d]
            idx = [k for k,name in enumerate(u["families"]) if name in keep]
            m = rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=draws)
            var[f][i] = (w[i]*(m@u["cost"][idx])/(m@u["energy"][idx])[:,None]).var(0)
    by = sum(var.values())[:,shared]
    observed = {a+b:rho(fits[a],fits[b]) for a,b in pairs}
    worst = min(observed.values())
    simulated = []
    for _ in range(200):
        draw = {f:(pooled+rng.normal(0,np.sqrt(var[f].sum(0))),fits[f][1]) for f in folds}
        simulated.append(min(rho(draw[a],draw[b]) for a,b in pairs))
    count = sum(table[d]["tokens"].sum(0) for d in DOMAINS)[shared]
    parts = np.array_split(np.argsort(count,kind="stable"),3)
    ranks = {f:rankdata(v[0][shared]) for f,v in fits.items()}
    shift = np.mean([np.abs(ranks[a]-ranks[b]) for a,b in pairs],0)
    order = np.argsort(pooled[shared],kind="stable")
    spread = by.sum(0)[order]/len(folds)**2
    ties = np.diff(pooled[shared][order])<np.sqrt(spread[1:]+spread[:-1])
    boot = np.zeros((draws,384))
    for i,d in enumerate(DOMAINS):
        u = table[d]
        m = rng.multinomial(len(u["energy"]),np.full(len(u["energy"]),1/len(u["energy"])),size=draws)
        boot += w[i]*(m@u["cost"])/(m@u["energy"])[:,None]
    boot[:,~support] = np.inf
    boot[:,list(excluded)] = np.inf
    frequency = np.bincount(np.argsort(boot,axis=1,kind="stable")[:,:PICKS].ravel(),minlength=384)/draws
    gains = []
    for f,keep in folds.items():
        for d in DOMAINS:
            inside = [name for name in table[d]["families"] if name in keep]
            for name in inside if len(inside)>1 else []:
                other = dict(fits,**{f:score(table,mix,"base",keep-{name})})
                gains.append((min(rho(other[a],other[b]) for a,b in pairs)-worst,d))
    top = max(gains)
    return dict(observed=observed,simulated=float(np.mean(simulated)),shared=int(shared.sum()),
                domains={d:float(by[i].sum()/by.sum()) for i,d in enumerate(DOMAINS)},
                support=dict(share=[float(by.sum(0)[p].sum()/by.sum()) for p in parts],
                             shift=[float(shift[p].mean()) for p in parts],tokens=[int(count[p].max()) for p in parts]),
                ties=float(ties.mean()),clear=int((frequency>=.95).sum()),
                influence=dict(families=len(gains),gain=float(top[0]),domain=top[1],
                               helpful=int(sum(g>.005 for g,_ in gains))))


def layer(args):
    out,root,l,rows,paths,mix,plan = args
    path = root/f"layer-{l}.json"
    if path.exists():
        require(read(path)["pin"]==digest(root/"plan.json"),"layer pin")
        return
    stats = data(out,paths,l)
    table = units(rows,stats)
    folds = {s:{r["family"] for r in rows if r["split"]==s} for s in "ABC"}
    result = dict(layer=l,pin=digest(root/"plan.json"),methods={},
                  noise=noise(table,mix,folds,plan["seed"]+l,plan["bootstrap"],protected(l)))
    picks = {s:{} for s in "ABC"}
    pools = {}
    for m in METHODS:
        scores = {s:score(table,mix,m,keep) for s,keep in folds.items()}
        chosen = {s:select([r for r in rows if r["split"]==s],stats,mix,3200+l,m,excluded=protected(l)) for s in "ABC"}
        pools[m] = select(rows,stats,mix,4200+l,m,excluded=protected(l))
        agreement = {a+b:rho(scores[a],scores[b]) for a,b in PAIRS}
        worst = None if None in agreement.values() else min(agreement.values())
        factor = needed(worst,plan["target"])
        overlap = {}
        for step in plan["steps"]:
            sets = {s:set(v["order"][:step]) for s,v in chosen.items()}
            overlap[str(step)] = {a+b:len(sets[a]&sets[b])/max(1,len(sets[a]|sets[b])) for a,b in PAIRS}
        sizes = {}
        for n in plan["partitions"]["sizes"]:
            reps = []
            for rep in range(plan["partitions"]["replicates"]):
                groups = [score(table,mix,m,g) for g in partitions(rows,n,plan["seed"]+rep)]
                reps.append([rho(x,y) for x,y in itertools.combinations(groups,2)])
            sizes[str(n)] = None if any(None in r for r in reps) else float(np.mean([min(r) for r in reps]))
        for s,v in chosen.items():
            picks[s][m] = v["order"][:PICKS]
        result["methods"][m] = dict(rho=agreement,worst=worst,families=None if factor is None else plan["families"]*factor,
                                    jaccard=overlap,masks={s:v["order"] for s,v in chosen.items()},pool=pools[m]["order"],
                                    partitions=sizes)
    if l in AUDIT:
        # The base folds must be the masks the frozen quality plan already holds for this layer.
        prior = read(out/"quality1/plan.json")["layers"][str(l)]["folds"]
        for s,v in result["methods"]["base"]["masks"].items():
            require(prior[s][str(len(v))]==v,"base drift")
        seen,truth,guess = set(),[],{m:[] for m in METHODS}
        for name in REPLAYS:
            replay = read(out/name/f"direct-{l}.json")
            actual = measured(replay["records"],mix)
            for key,mask in replay["masks"].items():
                if mask and frozenset(mask) not in seen:
                    seen.add(frozenset(mask))
                    truth.append(actual[key])
                    for m in METHODS:
                        guess[m].append(predicted(pools[m],mix,mask))
        result["replay"] = dict(masks=len(truth),rho={m:float(spearmanr(guess[m],truth).statistic) for m in METHODS})
    if all(len(v)==PICKS for p in picks.values() for v in p.values()):
        held = [values([r for r in rows if r["split"]!=s],stats,picks[s]) for s in "ABC"]
        result["held"] = [{d:dict(energy=t["energy"].tolist(),value={k:v.tolist() for k,v in t["value"].items()})
                           for d,t in fold.items()} for fold in held]
    atomic(path,result)
    print("layer",l,flush=True)


def report(root,plan,mix):
    layers = [read(root/f"layer-{l}.json") for l in range(40)]
    pin = digest(root/"plan.json")
    require(all(x["pin"]==pin for x in layers),"layer pin")
    held = [[{d:dict(energy=np.array(t["energy"]),value={k:np.array(v) for k,v in t["value"].items()})
              for d,t in fold.items()} for fold in x["held"]] for x in layers if "held" in x]
    costs = regret(held,mix,plan["seed"],plan["draws"],plan["alpha"])
    families = {m:[x["methods"][m]["families"] for x in layers] for m in METHODS}
    replay = {m:[x["replay"]["rho"][m] for x in layers if "replay" in x] for m in METHODS}
    summary = {}
    for m in METHODS:
        rows = [x["methods"][m] for x in layers]
        require(all(r["worst"] is not None for r in rows),"undefined fold agreement")
        worst = [r["worst"] for r in rows]
        k = plan["partitions"]["sizes"][-1]/plan["partitions"]["sizes"][0]
        small,large = (np.array([r["partitions"][str(n)] for r in rows],float) for n in plan["partitions"]["sizes"])
        summary[m] = dict(worst=worst,median=float(np.median(worst)),best=float(np.max(worst)),
                          passing=int(sum(w>=plan["target"] for w in worst)),
                          jaccard={s:dict(median=float(np.median([min(r["jaccard"][s].values()) for r in rows])),
                                          passing=int(sum(min(r["jaccard"][s].values())>=plan["jaccard"] for r in rows)))
                                   for s in map(str,plan["steps"])},
                          both=int(sum(r["worst"]>=plan["target"] and min(r["jaccard"][str(plan["steps"][-1])].values())>=plan["jaccard"]
                                       for r in rows)),
                          partitions=dict(small=float(np.nanmedian(small)),large=float(np.nanmedian(large)),
                                          projected=float(np.nanmedian(k*small/(1+(k-1)*small)))))
    spread = [x["noise"] for x in layers]
    atomic(root/"report.json",dict(
        plan=pin,layers=len(layers),held=len(held),audited=len(replay["base"]),summary=summary,costs=costs,replay=replay,
        verdict=verdict(plan,families,costs,replay),
        noise=dict(domains={d:float(np.median([x["domains"][d] for x in spread])) for d in DOMAINS},
                   observed=float(np.median([min(x["observed"].values()) for x in spread])),
                   simulated=float(np.median([x["simulated"] for x in spread])),
                   ties=float(np.median([x["ties"] for x in spread])),clear=[x["clear"] for x in spread],
                   shift=np.median([x["support"]["shift"] for x in spread],0).tolist(),
                   share=np.median([x["support"]["share"] for x in spread],0).tolist(),
                   gain=float(np.median([x["influence"]["gain"] for x in spread])),
                   helpful=float(np.median([x["influence"]["helpful"] for x in spread])),
                   top=sorted(d for d in {x["influence"]["domain"] for x in spread})),
        calibration=False,export=False))


def main(out,root):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","the GPU must be hidden")
    root.mkdir(exist_ok=True)
    rows,paths,mix = load(out)
    plan = dict(rev=revision(),seed=24122026,methods=METHODS,cap=CAP,picks=PICKS,steps=[2,8],target=.98,jaccard=.95,
                halving=.5,tolerance=.01,alpha=.0125,draws=2000,bootstrap=500,partitions=dict(sizes=[45,65],replicates=16),
                fit=len(rows),families=len({r["family"] for r in rows}),scored=sum(r["scored"] for r in rows),
                selection=digest(out/"repaircontrol1/selection.json"),quality=digest(out/"quality1/plan.json"),
                replay={n:{str(l):digest(out/n/f"direct-{l}.json") for l in AUDIT} for n in REPLAYS},
                rules=dict(stability="median projected families for the rank target at most half of current scoring",
                           cost="98.75% upper bound of mean per-layer held-out cost of 8 picks within 1% of current picks",
                           replay="mean rank agreement with replayed dev masks on audited layers not below current scoring"),
                estimate="each fold alone; cap weights a family at 2x the domain median energy; shrinkage pulls cost per "
                         "token to the domain value by jackknife variance",
                gpu=False,calibration=False,export=False)
    require(plan["fit"]==215 and plan["families"]==195,"fit set")
    freeze(root/"plan.json",plan)
    print("frozen",digest(root/"plan.json"),plan["fit"],plan["families"],plan["scored"],flush=True)
    with ProcessPoolExecutor(max_workers=20) as pool:
        list(pool.map(layer,[(out,root,l,rows,paths,mix,plan) for l in range(40)]))
    report(root,plan,mix)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:3]))
