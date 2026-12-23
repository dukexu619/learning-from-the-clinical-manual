"""Summarise the matched comparisons in SUMMARY4.md and summary4.json.

Test units are paired across conditions; seed metrics are averaged within each bootstrap resample."""
from __future__ import annotations

import ast
import csv
import json
import os
from pathlib import Path
import numpy as np
import bench_common as B
import bench4 as C
from bench4 import D, R, O, SEEDS, require, meta, old, previous

NBOOT = 2000


def cm_metric(cm, metric):
    cm = cm.astype(float)
    obs, pred = cm.sum(-1), cm.sum(-2)
    if metric == "macro_f1":
        return (2*cm.diagonal(axis1=-2,axis2=-1)/np.maximum(1,obs+pred)).mean(-1)
    k = cm.shape[-1]
    i = np.arange(k)
    w = (i[:,None]-i)**2 if metric == "qwk" else (i[:,None]!=i).astype(float)
    a = (cm*w).sum((-2,-1))*obs.sum(-1)
    b = ((obs @ w)*pred).sum(-1)
    return 1-np.divide(a,b,out=np.ones_like(a),where=b>0)


def resample(y, group, predictions, metric, k, nboot):
    """Sufficient statistics per group avoid copying all MESA epochs on every draw."""
    y = np.asarray(y,int)
    _, g = np.unique(group,return_inverse=True)
    ng = int(g.max())+1
    require(len(y)==len(g) and (y>=0).all() and (y<k).all(), "bad reference")
    matrices = []
    for p in predictions:
        p = np.asarray(p,int)
        require(p.shape == y.shape and (p>=0).all() and (p<k).all(), "bad prediction")
        matrices.append(np.bincount((g*k+y)*k+p,minlength=ng*k*k).reshape(ng,k*k))
    A = np.stack(matrices,1).astype(float).reshape(ng,-1)
    rng = np.random.default_rng(0)
    vals = []
    for start in range(0,nboot,64):
        size = min(nboot-start,64)
        ind = rng.integers(ng,size=(size,ng))
        freq = np.bincount((ind+ng*np.arange(size)[:,None]).ravel(),minlength=size*ng)
        cm = (freq.reshape(size,ng) @ A).reshape(size,len(predictions),k,k)
        vals.extend(cm_metric(cm,metric).mean(1))
    by_group = A.reshape(ng,len(predictions),k,k)
    return cm_metric(by_group.sum(0),metric), np.array(vals), by_group


class Report:
    def __init__(self):
        self.rows, self.samples, self.boot = [], {}, {}

    def add(self, name, y, g, P, metric, k, detail=False):
        values, draws, cm = resample(y,g,P,metric,k,NBOOT)
        self.samples[name] = values
        self.boot[name] = draws
        total = cm.sum(0)
        f1 = 2*total.diagonal(axis1=-2,axis2=-1)/np.maximum(1,total.sum(-1)+total.sum(-2))
        info = dict(metric=metric, n=len(y), groups=len(cm), scores=values.tolist(),
                    mean=float(values.mean()), sd=float(values.std()), f1=f1.mean(0).tolist())
        if detail:
            nights = cm_metric(cm,metric).mean(1)
            info["night_kappa_p10_median_p90"] = np.percentile(nights,[10,50,90]).tolist()
            info["tst_mae_min"] = float(.5*np.abs(cm[:,:,0,:].sum(-1)-cm[:,:,:,0].sum(-1)).mean())
        self.rows.append((name,info))

    def pair(self,a,b):
        if a not in self.samples or b not in self.samples:
            self.rows.append((a+" minus "+b,dict(status="missing arm")))
            return
        delta = self.samples[a] - self.samples[b]
        d = self.boot[a] - self.boot[b]
        ok = np.isfinite(d)
        require(ok.any(),"no valid bootstrap replicates")
        self.rows.append((a+" minus "+b,dict(delta=float(delta.mean()),seed_deltas=delta.tolist(),
                          ci95=np.percentile(d[ok],[2.5,97.5]).tolist(), valid=int(ok.sum()))))


def sleep(r):
    s = C.Study("sleep")
    y, g = (s.m[key][s.test] for key in ("y","subj"))
    for name,p in s.labels.items():
        r.add("T_"+name,y,g,[p[s.test]],"kappa",5,True)
    raw = meta("sleep3")["pseudo_mm_eogemg"][s.test]
    r.add("T_full_raw",y,g,[raw],"kappa",5,True)
    r.pair("T_eogemg","T_full_raw")
    r.pair("T_eogemg","T_eeg")
    from sleep_hmm import smooth_soft
    def add(name,p):
        r.add(name,y,g,p.argmax(2),"kappa",5,True)
        r.add(name+"_smooth",y,g,[smooth_soft(v,g) for v in p],"kappa",5,True)
        r.pair(name+"_smooth",name)
    add("full",s.base)
    r.pair("full","T_eogemg")
    for a in ("eeg","eog"):
        if all(C.newfile("sleep",a,i).exists() for i in SEEDS):
            add(a,np.stack([s.read(a,i)["p"] for i in SEEDS]))
    for a,b in (("full","eeg"),("eog","eeg"),("full","eog"),("full_smooth","eeg_smooth")):
        r.pair(a,b)
    for name,paths in (("legacy",old("sleep","hmm")),("student_4ch",old("sleepmm","mm"))):
        if all(p.is_file() for p in paths):
            r.add(name,y,g,previous(paths,len(y),5).argmax(2),"kappa",5,True)
        r.pair("full",name)


def images(r,t):
    s = C.Study(t)
    y,g = (s.m[key][s.test] for key in ("y","groups"))
    k = s.k
    def add(name,ps):
        r.add(name,y,g,ps,B.PRIMARY[t],k)
    def score(name,p):
        v = p[s.test]
        ok = v>=0
        count = np.bincount(y,minlength=k)
        tp = np.bincount(y[v==y],minlength=k)
        r.rows.append((name+" coverage",dict(parsed_pool=int((p[s.pool]>=0).sum()), pool=len(s.pool),
            parsed_test=int(ok.sum()),test=len(v),recall_all=(tp/np.maximum(count,1)).tolist(),
            class_counts=count.tolist(),conditional=getattr(B,B.PRIMARY[t])(y[ok],v[ok],k) if ok.any() else None)))
        add(name,[np.maximum(v,0)])
    score("manual_T",s.labels["manual"])
    add("manual_S",s.base.argmax(2))
    r.pair("manual_S","manual_T")
    if t=="dr":
        for N in [100,0]:
            paths = old(t,"-",N,"gold")
            label = "stratified100" if N else "all_gold"
            if all(p.is_file() for p in paths):
                add(label, previous(paths,len(y),k).argmax(2))
            r.pair("manual_S",label)
    if (s.predicted(True) == -2).any():
        r.rows.append(("names only",dict(status="not complete")))
    else:
        score("names_T",s.predicted())
        r.pair("manual_T","names_T")
        if not s.todo():
            add("names_S",[s.read("names",i)["p"].argmax(1) for i in SEEDS])
        r.pair("manual_S","names_S")
    for teacher in ["vlm72b","qwen3vl"]:
        for loss in ["ce","gce"]:
            paths = old(t,teacher,loss=loss)
            if all(p.is_file() for p in paths):
                add(teacher+"_"+loss,previous(paths,len(y),k).argmax(2))
        r.pair(teacher+"_gce",teacher+"_ce")
    if t=="dr":
        budget = C.Study("budget")
        if not budget.todo():
            data = [budget.read("random",i) for i in SEEDS]
            for key in C.fields("random"):
                add(key,[v[key].argmax(1) for v in data])
            for n in (20,100):
                r.pair(f"tuned{n}",f"gold{n}")
                r.pair("manual_S",f"gold{n}")
                r.pair("base",f"gold{n}")
                for seed in SEEDS:
                    idx = C.random_subset(s.pool,seed,n)
                    with np.load(C.newfile("budget","random",seed)) as z:
                        require(np.array_equal(idx,z[f"idx{n}"]), "incorrect random draw")
                    r.rows.append((f"random {n} s{seed}", dict(n=len(idx),counts=np.bincount(s.m["y"][idx],minlength=5).tolist())))
        else:
            r.rows.append(("random budgets",dict(status="not complete")))


def budgets(r,t):
    m = meta(t)
    pool = m["split"]==0
    g = m[{"ecg":"patient","sleep":"subj"}.get(t,"groups")]
    y = m["y"].astype(int)
    k = B.NUM_CLASSES[t]
    r.rows.append((t+" flow",dict(pool=int(pool.sum()),test=int((~pool).sum()),
            pool_units=len(np.unique(g[pool])),test_units=len(np.unique(g[~pool])),
            pool_counts=np.bincount(y[pool],minlength=k).tolist(),test_counts=np.bincount(y[~pool],minlength=k).tolist())))
    arm = "cnx_512" if t in C.PX else "cnn"
    logs = {}
    for folder in (Path(B.results_dir())/"full",R):
        for f in (folder/"runs").glob(f"{t}__{arm}__gold*.jsonl"):
            for line in f.read_text().splitlines():
                if line.strip():
                    a = json.loads(line)
                    if "n_train" in a:
                        logs[a["N"],a["seed"]] = a["n_train"]
    for n in B.PROTO[t]["ours_Ns"]:
        for seed in SEEDS:
            idx = B.sample_gold(t,y[pool],g[pool],n,seed,k)
            r.rows.append((f"{t} N{n} s{seed}",dict(reconstructed_n=len(idx),logged_n=logs.get((n,seed)),
                    units=len(np.unique(g[pool][idx])),class_counts=np.bincount(y[pool][idx],minlength=k).tolist())))


def external(r,t):
    m = meta(t)
    te = m["split"]==1
    mod = {"isic":"skin","chapman":"ecg"}.get(t,"dr")
    k = B.NUM_CLASSES[mod]
    sub = m["sinus"][te].astype(bool) if mod=="ecg" else np.ones(int(te.sum()),bool)
    y = m["abnormal"][te][sub] if mod=="ecg" else m["y"][te]
    g = m["groups"][te][sub]
    require(not np.intersect1d(g,m["groups"][~te]).size,"overlapping external split")
    flow = dict(pool=int((~te).sum()), test=int(te.sum()), evaluated=len(y), units=len(np.unique(g)),
                counts=np.bincount(y.astype(int),minlength=2 if mod=="ecg" else k).tolist())
    if t=="isic":
        file = Path(os.getenv("ISIC_DIR","."))/"ISIC_2019_Training_Metadata.csv"
        if file.is_file():
            with file.open(encoding="utf-8-sig",newline="") as stream:
                lesion = {a["image"]:a.get("lesion_id","") for a in csv.DictReader(stream)}
            flow["fallback_test"] = sum(not lesion.get(i) for i in m["ids"][te].astype(str))
            flow["fallback_pool"] = sum(not lesion.get(i) for i in m["ids"][~te].astype(str))
    r.rows.append((t+" flow",flow))
    for label in ("sup","zl","adapt","local_zl"):
        paths = [R/"ext"/f"{mod}__{t}__{label}__s{s}.npy" for s in SEEDS]
        if not all(p.is_file() for p in paths):
            r.rows.append((label,dict(status="missing external predictions")))
            continue
        p = previous(paths,int(te.sum()),k).astype(np.float32)[:,sub]
        if mod=="ecg":
            from sklearn.metrics import roc_auc_score
            require(len(np.unique(g))==len(g),"AUROC routine expects one record per unit")
            scores = 1-p[:,:,0]
            vals = np.array([roc_auc_score(y,x) for x in scores])
            # Shared record multiplicities, with exact tie handling for float16 probabilities.
            rng = np.random.default_rng(0)
            ranks = [np.unique(x,return_inverse=True)[1] for x in scores]
            draws = []
            for _ in range(NBOOT):
                ix = rng.integers(len(y),size=len(y))
                pos = y[ix].astype(bool)
                if pos.all() or not pos.any():
                    draws.append(np.nan)
                    continue
                auc = []
                for rank in ranks:
                    a = rank[ix]
                    neg = np.bincount(a[~pos], minlength=len(y))
                    auc.append((neg.cumsum()[a[pos]]-.5*neg[a[pos]]).mean()/neg.sum())
                draws.append(np.mean(auc))
            r.samples[label],r.boot[label] = vals,np.array(draws)
            r.rows.append((label,dict(metric="AUROC", scores=vals.tolist(),mean=float(vals.mean()),
                                       ensemble_auroc=float(roc_auc_score(y,scores.mean(0))))))
        else:
            r.add(label,y,g,p.argmax(2),B.PRIMARY[mod],k)
    for a,b in (("adapt","zl"),("adapt","local_zl"),("adapt","sup"),("zl","sup")):
        r.pair(a,b)


def ecg(r):
    from ecg_ptbxl import SUPER
    root = Path(os.environ["PTBXL"])
    with (root/"scp_statements.csv").open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f)
        lookup = {row[reader.fieldnames[0]]:row["diagnostic_class"] for row in reader if row["diagnostic_class"]}
    by_id = {}
    counts = {}
    with (root/"ptbxl_database.csv").open(encoding="utf-8-sig",newline="") as f:
        for record in csv.DictReader(f):
            fold = int(record["strat_fold"])
            part = "pool" if fold<9 else "reserved" if fold==9 else "test"
            c = counts.setdefault(part,dict(total=0,unmapped=0,multiple_classes=0,tied_top=0))
            c["total"] += 1
            top = {}
            for code,v in ast.literal_eval(record["scp_codes"]).items():
                if code in lookup:
                    cls = lookup[code]
                    top[cls] = max(top.get(cls,0.),float(v))
            if not top:
                c["unmapped"] += 1
                continue
            tied = list(top.values()).count(max(top.values())) > 1
            c["multiple_classes"] += int(len(top)>1)
            c["tied_top"] += int(tied)
            by_id[int(record["ecg_id"])] = (SUPER.index(max(top,key=top.get)), tied, len(top))
    r.rows.extend(counts.items())
    m, v2 = meta("ecg"),meta("ecg2")
    require(np.array_equal(m["ecg_id"],v2["ecg_id"]), "ECG order mismatch")
    ref = np.array([by_id[i] for i in m["ecg_id"]])
    require(np.array_equal(m["y"],ref[:,0]), "dominant labels changed")
    te = m["split"]==1
    y,g = m["y"][te],m["patient"][te]
    P = {"rule":[v2["pseudo_v2"][te]],"legacy":[m["pseudo_classical"][te]]}
    paths = old("ecg","v2")
    if all(p.is_file() for p in paths):
        P["student"] = previous(paths,len(y),5).argmax(2)
    age = v2["age"][te]
    for desc,mask in {"all":np.ones(len(y),bool),"untied":ref[te,1]==0,
                      "single":ref[te,2]==1,"age<60":age<60,"age>=60":age>=60}.items():
        if not mask.any():
            continue
        r.rows.append((desc,dict(n=int(mask.sum()),counts=np.bincount(y[mask],minlength=5).tolist())))
        for name,ps in P.items():
            r.add(desc+" "+name,y[mask],g[mask],[p[mask] for p in ps],"macro_f1",5)
        r.pair(desc+" rule",desc+" legacy")
        r.pair(desc+" student",desc+" rule")


def rare(r,t):
    """Reuse the full-pool classifier of the second stage. Drop draws without both outcomes from binary inference."""
    from bench2_rare import prep_X, lr_fit_predict
    if t=="chapman":
        m = meta(t)
        names = m["code_names"]
        yy = m["code_y"]
        # Match the Chapman-to-rule mapping in bench3_prep. The reference label is RBBB.
        rule_names = list(m["rule_names"])
        calls = m["rule"][:, [rule_names.index("CRBBB" if name == "RBBB" else name) for name in names]]
        features = np.c_[m["numeric_v2"],m["rhythm"]]
        group = m["groups"]
    else:
        m, z = meta("ecg"),meta(t)
        group = m["patient"]
        field = "rare" if t=="ecg2" else "rhythm"
        names, yy, calls = (z[field+"_"+k] for k in ("codes","y","rule"))
        features = meta("ecg2")["numeric_v2"]
        if t=="ecg3":
            features = np.c_[features,z["rhythm"]]
            require(dict(zip(names,yy[m["split"]==1].sum(0))) == dict(AFIB=144,SBRAD=63,STACH=82,PVC=113),
                    "pre-correction or different rhythm labels")
    pool = m["split"]==0
    X = prep_X(features,np.flatnonzero(pool))
    _,g = np.unique(group[~pool],return_inverse=True)
    for j,c in enumerate(names):
        y = yy[~pool,j].astype(bool)
        p = calls[~pool,j].astype(bool)
        a,b = int(yy[pool,j].sum()),int(pool.sum()-yy[pool,j].sum())
        if min(a,b,y.sum(),(~y).sum())==0:
            r.rows.append((str(c),dict(status="missing class")))
            continue
        lr,_ = lr_fit_predict(X[pool],yy[pool,j],X[~pool])
        cnt = lambda mask: np.bincount(g[mask],minlength=int(g.max()+1))
        M = np.stack([cnt(y),cnt(~y),cnt(y&p),cnt(~y&~p),cnt(y&lr),cnt(~y&~lr)],1).astype(float)
        def delta(A):
            pos,neg,tp,tn,tp2,tn2 = A.T
            return .5*((tp-tp2)/pos+(tn-tn2)/neg)
        rng = np.random.default_rng(0)
        bs = []
        for i in range(0,NBOOT,64):
            n = min(64,NBOOT-i)
            draw = rng.integers(len(M),size=(n,len(M)))+np.arange(n)[:,None]*len(M)
            sample = np.bincount(draw.ravel(),minlength=n*len(M)).reshape(n,-1) @ M
            bs.extend(delta(sample[(sample[:,:2]>0).all(1)]))
        pos,neg,tp,tn,tp2,tn2 = M.sum(0)
        r.rows.append((str(c),dict(pool_pos=a,pool_neg=b, test_pos=int(pos),test_neg=int(neg),
                      tp=int(tp),tn=int(tn),sens=tp/pos,spec=tn/neg,rule_ba=.5*(tp/pos+tn/neg),
                      lr_ba=.5*(tp2/pos+tn2/neg),delta=float(delta(M.sum(0))),valid=len(bs),
                      ci95=np.percentile(bs,[2.5,97.5]).tolist(),
                      fewshot_neg={str(k):min(20*k,b) for k in (5,10,20,50) if a>=k})))


def agreement(r):
    from scipy.stats import spearmanr
    from bench3_collect import Ctx, t5_labelfree
    class Clean(Ctx):
        def csv(self,name):
            return None if name=="skin_medgemma.csv" else super().csv(name)
    data = {}
    t5_labelfree(Clean("full",NBOOT),[],data)
    points = data["labelfree"]["points"]
    require(len(points)==12 and not any(p[:2]==["skin","medgemma"] for p in points), "incomplete H16")
    for omit in ["none","dr","skin","sleep","ecg"]:
        p = np.array([row[2:] for row in points if row[0]!=omit])
        if np.unique(p[:,0]).size > 1 and np.unique(p[:,2]).size > 1:
            r.rows.append(("omit "+omit,dict(n=len(p),rho=float(spearmanr(p[:,0],p[:,2])[0]))))
        else:
            r.rows.append(("omit "+omit,dict(n=len(p),status="undefined for constant ranks")))


def signature(name):
    """Keep immutable CPU analyses when only an unrelated GPU group has changed."""
    paths = list(Path(__file__).parent.glob("*.py"))
    tags = name.split()[0]
    if "budgets" in name:
        paths += [D/f"{tags}_meta.npz"]
        for root in (Path(B.results_dir())/"full",R):
            paths.extend((root/"runs").glob(f"{tags}__*__gold*.jsonl"))
    elif "external" in name:
        paths += [D/f"{tags}_meta.npz", Path(os.getenv("ISIC_DIR","."))/"ISIC_2019_Training_Metadata.csv"]
        paths.extend((R/"ext").glob(f"*__{tags}__*.npy"))
    else:
        paths.extend(D.glob("*_meta.npz"))
        if name=="PTB-XL":
            paths.extend(Path(os.environ["PTBXL"]).glob("*.csv"))
        if name=="agreement":
            paths.append(R/"summary2.json")
        for folder,pattern in (("preds","*.npy"),("vlm2","*.csv")):
            paths.extend((R/folder).glob(pattern))
        if name in C.TASKS:
            paths.extend((O/name).rglob("*.npz"))
        if name=="dr":
            paths.extend((O/"budget").glob("*.npz"))
    items = []
    for p in sorted(paths):
        if p.suffix==".py":
            items.append(C.digest(p.name,p.read_bytes().hex()))
        elif p.exists():
            stat = p.stat()
            items.append((str(p),stat.st_size,stat.st_mtime_ns))
    return C.digest(NBOOT,items)


def collect(needed=False):
    sections = {"sleep":sleep,"PTB-XL":ecg,"agreement":agreement}
    for t in C.PX:
        sections[t] = lambda r,t=t: images(r,t)
    for t in ("sleep","dr","skin","ecg"):
        sections[t+" budgets"] = lambda r,t=t: budgets(r,t)
    for t in ("messidor","idrid","isic","chapman"):
        sections[t+" external"] = lambda r,t=t: external(r,t)
    for t in ("ecg2","ecg3","chapman"):
        sections[t+" rare"] = lambda r,t=t: rare(r,t)
    signatures = {name:signature(name) for name in sections}
    cache = O/"sections.json"
    prior = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if needed:
        if signatures==prior and all((O/f).is_file() for f in ("summary4.json","SUMMARY4.md")):
            raise SystemExit(10)
        print("CPU work:",[k for k in signatures if signatures[k]!=prior.get(k)])
        return
    O.mkdir(parents=True,exist_ok=True)
    prior_data = json.loads((O/"summary4.json").read_text(encoding="utf-8")) if prior and (O/"summary4.json").is_file() else {}
    lines = ["# Bench4 follow-up", "", f"Paired percentile intervals, {NBOOT} draws. Differences use the mean of per-seed metrics.",
             "Seed SD describes fitted models. CIs condition on these fits. Missing comparisons remain unestimated.",
             "Sleep F1 order W, N1, N2, N3, REM. Rare deltas compare rule minus all-pool manual-feature LR.", ""]
    report = {}
    for name,fn in sections.items():
        print("collect",name,flush=True)
        r = Report()
        try:
            if name in prior_data and prior.get(name)==signatures[name]:
                r.rows.extend(prior_data[name].items())
            else:
                fn(r)
        except (FileNotFoundError,KeyError,ValueError,OSError) as exc:
            print("INCOMPLETE",name,str(exc),flush=True)
            r.rows.append(("INCOMPLETE",dict(status=str(exc))))
        report[name] = dict(r.rows)
        lines.extend(["## "+name,"","| Comparison | Result |","|---|---|"])
        for key,row in r.rows:
            if "delta" in row:
                lo,hi = row["ci95"]
                text = f'{row["delta"]:+.4f} [{lo:+.4f}, {hi:+.4f}] ({row["valid"]} draws)'
                if "tp" in row:
                    text += f' · TP {row["tp"]}/{row["test_pos"]}, TN {row["tn"]}/{row["test_neg"]}, BA {row["rule_ba"]:.3f} vs {row["lr_ba"]:.3f}'
            elif "mean" in row:
                text = f'{row["metric"]} {row["mean"]:.4f}'
                if len(row["scores"])>1:
                    text += f' ± {np.std(row["scores"]):.4f}'
                if "tst_mae_min" in row:
                    text += f' · TST MAE {row["tst_mae_min"]:.1f} min · F1 '+", ".join(f"{x:.3f}" for x in row["f1"])
            else:
                text = " · ".join(f"{k} {v}" for k,v in row.items())
            lines.append(f"| {key} | {text} |")
        lines.append("")
    for name,text in (("summary4.json",json.dumps(report,indent=2,allow_nan=False)),
                      ("SUMMARY4.md","\n".join(lines)),("sections.json",json.dumps(signatures))):
        tmp = O/(name+".tmp")
        tmp.write_text(text,encoding="utf-8")
        tmp.replace(O/name)
    print("Wrote",O/"SUMMARY4.md")


if __name__=="__main__":
    import sys
    collect("--needed" in sys.argv)
