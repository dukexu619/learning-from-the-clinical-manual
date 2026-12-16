"""Synthetic CPU checks. No clinical data, network requests or Slurm calls."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import os
import sys
from types import SimpleNamespace
import numpy as np
import bench_common as B
import bench4 as C
import bench4_collect as A


class Checks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        env = patch.dict(os.environ, {"PTBXL": str(root), "ISIC_DIR": str(root), "BENCH_RESULTS":str(root),
                                      "BENCH_DIR":str(root),"BENCH_RESULTS2":str(root)})
        env.start()
        self.addCleanup(env.stop)
        for mod in (A,C):
            for key in ("O","R","D"):
                path = root/key
                path.mkdir(exist_ok=True)
                p = patch.object(mod,key,path)
                p.start()
                self.addCleanup(p.stop)
        p = patch.object(A,"NBOOT",50)
        p.start()
        self.addCleanup(p.stop)

    def test_paired_statistics(self):
        rng = np.random.default_rng(1)
        for metric,k in (("kappa",5),("qwk",5),("macro_f1",7)):
            y = rng.integers(k,size=108)
            g = np.repeat(np.arange(36),3)
            ps = [rng.integers(k,size=108) for _ in range(5)]
            r = A.Report()
            r.add("student",y,g,ps,metric,k)
            r.add("teacher",y,g,[y],metric,k)
            r.pair("student","teacher")
            ci = B.boot_ci_diff(y,g,ps,[y],metric,nboot=A.NBOOT,k=k)
            np.testing.assert_allclose(ci,r.rows[-1][1]["ci95"])
            r.pair("student","student")
            np.testing.assert_allclose(r.rows[-1][1]["ci95"],[0,0])

    def test_subsets(self):
        pool = np.arange(10,510)
        for seed in C.SEEDS:
            x,y = [C.random_subset(pool,seed,n) for n in (20,100)]
            self.assertTrue(len(set(y))==100 and len(x)==20 and set(x)<=set(y)<=set(pool))
            np.testing.assert_equal(y,C.random_subset(pool,seed,100))

    def test_prompts(self):
        for t,keep,drop in [("skin","melanoma","irregular streaks"),("dr","Severe NPDR","microaneurysms")]:
            full,names = C.prompts(t)
            self.assertIn(keep,names)
            self.assertIn(drop,full)
            self.assertNotIn(drop,names)
            self.assertEqual(full.splitlines()[-1],names.splitlines()[-1])

    def test_csv_alignment(self):
        path = C.R/"vlm2/dr_qwen3vl.csv"
        path.parent.mkdir()
        path.write_text("id_code,real,pseudo\nb,0,1\na,1,2\n")
        m = dict(ids=np.array(["a","b"]),y=np.array([1,0]))
        np.testing.assert_equal(C.manual_labels("dr",m),[2,1])
        m["ids"][1]="a"
        with self.assertRaises(ValueError):
            C.manual_labels("dr",m)

    def test_teacher_blocks(self):
        s = object.__new__(C.Study)
        s.sig,s.task,s.k = "abc","dr",5
        s.m = dict(y=np.zeros(270),ids=np.arange(270).astype(str))
        p,i,j = next(s.chunks())
        C.atomic(p,sig=s.sig,ids=s.m["ids"][:j],labels=np.zeros(j,int))
        self.assertEqual((s.predicted(True)==-2).sum(),14)
        with self.assertRaises(FileNotFoundError):
            s.predicted()
        s.sig="changed"
        with self.assertRaises(ValueError):
            s.predicted(True)

    def test_vlm_replay_and_resume(self):
        import vlm2_teacher as V
        s = object.__new__(C.Study)
        s.pool = np.arange(250)
        s.sig,s.task,s.t,s.k = "fixed","dr","dr",5
        s.m = dict(y=np.arange(270)%5,ids=np.arange(270).astype(str))
        s.labels = {"manual":np.arange(270)%5}
        calls = []

        class Fake:
            def __init__(self,*args):
                self.llm = self
            def prompt(self,text,image,prefix):
                return text+prefix
            def generate(self,requests,*args,**kw):
                calls.append(len(requests))
                for req in requests:
                    value = str(int(req["multi_modal_data"]["image"])%5)
                    lp = SimpleNamespace(decoded_token=value, logprob=-.001)
                    yield SimpleNamespace(outputs=[SimpleNamespace(text=value,logprobs=[{0:lp}])])

        module = SimpleNamespace(SamplingParams=lambda **kw:kw)
        with patch.dict(sys.modules,{"vllm":module}), patch.dict(os.environ, {"HF_BIG":"offline"}), \
                patch.object(V,"Engine",Fake), patch.object(V,"image_loader",lambda *a: str), patch("builtins.print"):
            C.teacher(s)
            C.teacher(s)
            self.assertEqual(calls,[32,256,14])
            np.testing.assert_equal(s.predicted(),s.labels["manual"])
            list(s.chunks())[1][0].unlink()
            s.labels["manual"] = np.zeros(270,int)
            with self.assertRaisesRegex(ValueError,"drift"):
                C.teacher(s)
            self.assertEqual(calls[-1],32)

    def test_image_report(self):
        n = 3662
        y = (np.arange(n)+3)%5
        test = np.arange(n)>=2197
        labels = y.copy()
        labels[2197:2329] = 4-labels[2197:2329]
        np.savez(C.D/"dr_meta.npz",y=y,groups=np.arange(n),ids=np.arange(n).astype(str),split=test.astype(int))
        csv = C.R/"vlm2/dr_qwen3vl.csv"
        csv.parent.mkdir()
        csv.write_text("id_code,real,pseudo\n"+"".join(f"{i},{y[i]},{labels[i]}\n" for i in range(n)))
        p = y[test].copy()
        p[:120] = 4-p[:120]
        for path in C.old("dr","qwen3vl"):
            path.parent.mkdir(exist_ok=True)
            np.save(path,np.eye(5)[p])
        s = C.Study("dr")
        for path,i,j in s.chunks():
            C.atomic(path,ids=s.m["ids"][i:j],labels=labels[i:j],sig=s.sig)
        for a,seed in s.todo():
            C.atomic(C.newfile("dr",a,seed),arm=a,seed=seed,sig=s.sig,teacher=C.digest(labels),p=np.eye(5)[p])
        r = A.Report()
        A.images(r,"dr")
        self.assertEqual(dict(r.rows)["manual_S minus names_S"]["delta"],0)

    def test_sleep_resume_and_reporting(self):
        rng = np.random.default_rng(2)
        g = np.repeat(np.arange(270),5)
        y = np.tile(np.arange(5),270)
        test = g>=135
        np.savez(C.D/"sleep_meta.npz",y=y,subj=g,split=test.astype(int),subj_names=np.arange(270).astype(str))
        # For balanced labels expected agreement can be set within 1e-3 at this sample size.
        def approx(k):
            p = (y+1)%5
            sel = np.flatnonzero(test)[:round((.2+.8*k)*test.sum())]
            p[sel] = y[sel]
            return p
        np.savez(C.D/"sleep3_meta.npz",pseudo_mm_eeg_hmm=approx(.222),pseudo_mm_eog_hmm=approx(.292),
                 pseudo_mm_eogemg_hmm=approx(.324),pseudo_mm_eogemg=approx(.298))
        for path in C.old("sleep","mm"):
            path.parent.mkdir(exist_ok=True)
            np.save(path,np.eye(5)[approx(.376)[test]])
        np.save(C.D/"sleep_x.npy",np.zeros((len(g),6000),dtype=np.int8))
        s = C.Study("sleep")
        self.assertEqual(len(s.todo()),10)
        self.assertIn("READY",s.preflight())
        for arm,seed in s.todo():
            C.atomic(C.newfile("sleep",arm,seed),sig=s.sig,seed=seed,arm=arm,p=np.eye(5)[rng.integers(5,size=test.sum())])
        self.assertEqual(s.preflight(),"DONE")
        r = A.Report()
        A.sleep(r)
        self.assertIn("delta",dict(r.rows)["full minus eeg"])
        with patch("builtins.print"):
            A.collect()
            with self.assertRaises(SystemExit) as ex:
                A.collect(needed=True)
            self.assertEqual(ex.exception.code,10)
            C.newfile("sleep","eog",0).unlink()
            A.collect(needed=True)
            A.collect()
        report = json.loads((C.O/"summary4.json").read_text())
        self.assertEqual(report["sleep"]["full minus eog"]["status"],"missing arm")
        self.assertEqual(s.todo(),[("eog",0)])
        C.atomic(C.newfile("sleep","eeg",0),sig="wrong",arm="eeg",seed=0)
        with self.assertRaises(ValueError):
            s.todo()

    def test_external(self):
        rng = np.random.default_rng(123)
        for mod,t,k in (("skin","isic",7),("ecg","chapman",5)):
            g = np.arange(100)
            y = g%2
            np.savez(C.D/f"{t}_meta.npz",split=(g>=50).astype(int),groups=g if mod=="ecg" else g//2,
                     ids=g.astype(str),y=y,abnormal=y.astype(bool),sinus=g%3!=0)
            if t=="isic":
                path = Path(os.environ["ISIC_DIR"]) / "ISIC_2019_Training_Metadata.csv"
                path.write_text("image,lesion_id\n" + "".join(f"{i},lesion{i//2}\n" for i in g[:96]))
            for route in ("sup","zl","adapt","local_zl"):
                for seed in C.SEEDS:
                    path = C.R/"ext"/f"{mod}__{t}__{route}__s{seed}.npy"
                    path.parent.mkdir(exist_ok=True)
                    np.save(path,rng.dirichlet(np.ones(k),size=50))
            r = A.Report()
            A.external(r,t)
            self.assertEqual(dict(r.rows)["adapt minus local_zl"]["valid"],A.NBOOT)
            if t=="isic":
                self.assertEqual(dict(r.rows)["zl"]["groups"],25)
                self.assertEqual(dict(r.rows)["isic flow"]["fallback_test"],4)

    def test_validation(self):
        with self.assertRaises(ValueError):
            C.probs(np.zeros((10,5)),10,5)
        with self.assertRaises(ValueError):
            C.check_split("sleep",dict(subj=np.array([0,0]),split=np.array([0,1]),y=np.array([0,1])))

    def test_chapman_rare_mapping(self):
        index = np.arange(60)
        gold = (index % 2 == 0)[:, None]
        np.savez(C.D / "chapman_meta.npz", code_names=["RBBB"], code_y=gold,
                 rule_names=["CRBBB"], rule=gold, numeric_v2=index[:, None], rhythm=(index % 2)[:, None],
                 groups=index, split=(index >= 30).astype(int))
        r = A.Report()
        A.rare(r, "chapman")
        row = dict(r.rows)["RBBB"]
        self.assertEqual((row["test_pos"], row["tp"], row["tn"], row["rule_ba"]), (15, 15, 15, 1.0))


if __name__=="__main__":
    unittest.main(verbosity=2)
