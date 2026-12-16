"""nc_data.py - every number plotted in the Nature Communications figures, read from the result files.

Sources (copied from Snellius, never edited by hand):
  results/SUMMARY2.md   bench2 tables (teachers, students, endpoints, rare PTB-XL codes)
  results/SUMMARY3.md   bench3 tables (dose-response, sleep ladder, external, rhythm/Chapman, ECG images)
A few numbers come from the earlier protocol and are already in the manuscript; they are listed in EARLIER with
their provenance (docs/PROJECT_STATE.md, docs/WORK_SUMMARY.md).
"""
from __future__ import annotations
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
S2 = open(os.path.join(ROOT, "results", "SUMMARY2.md"), encoding="utf-8").read()
S3 = open(os.path.join(ROOT, "results", "SUMMARY3.md"), encoding="utf-8").read()

NUM = r"[-+]?\d*\.\d+|[-+]?\d+"


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def section(text, start, end=None):
    i = text.index(start)
    j = text.index(end, i + len(start)) if end else len(text)
    return text[i:j]


def rows(block):
    return [_cells(l) for l in block.splitlines() if l.startswith("|") and not l.startswith("|---")]


def mean_sd(cell):
    v = [float(x) for x in re.findall(NUM, cell)]
    return (v[0], v[1] if len(v) > 1 else 0.0)


# ---------------------------------------------------------------- bench2 students (T2 of SUMMARY2)
_T2 = rows(section(S2, "## T2.", "## T3."))


def student(task, arm, regime, teacher, loss, N):
    for r in _T2:
        if r[:6] == [task, arm, regime, teacher, loss, str(N)]:
            return mean_sd(r[7])
    raise KeyError((task, arm, regime, teacher, loss, N))


_T1 = rows(section(S2, "## T1.", "## T2."))


def teacher(task, name):
    for r in _T1:
        if r[0] == task and r[1].split(" ")[0] == name:
            return float(r[2])
    raise KeyError((task, name))


def endpoint(task_title, source):
    """SUMMARY2 T5 rows: returns (sens, spec, auroc) means."""
    blk = section(S2, task_title, "**", ) if False else None
    i = S2.index(task_title); blk = S2[i:S2.index("\n\n**", i + 5) if "\n\n**" in S2[i + 5:] else len(S2)]
    for r in rows(blk):
        if r[0] == source:
            return tuple(mean_sd(c)[0] if re.search(NUM, c) else float("nan") for c in r[1:4])
    raise KeyError((task_title, source))


_RARE2 = rows(section(S2, "## T6.", "## T7."))


def rare_ptbxl(code, feat="manual_features"):
    """bench2 T6: dict(rule, distil, k5, k10, k20, k50, all) for a PTB-XL code."""
    for r in _RARE2:
        if r[1] == f"{code} [{feat}]":
            g = lambda c: mean_sd(c) if re.search(NUM, c) else (float("nan"), 0.0)
            return dict(n=int(r[2]), rule=float(r[3]), distil=g(r[4])[0], k5=g(r[5]), k10=g(r[6]), k20=g(r[7]),
                        k50=g(r[8]), all=g(r[10])[0])
    raise KeyError(code)


_T4S2 = rows(section(S2, "## T4. Sleep", "## T5."))[1:]


def sleep_hmm2(config):
    """SUMMARY2 T4: (raw kappa, kappa + transition smoothing) for e.g. 'cnn zl hmm ce'."""
    for r in _T4S2:
        if r[0] == config:
            return float(r[1]), float(r[2])
    raise KeyError(config)


# ---------------------------------------------------------------- bench3 (SUMMARY3)
_DOSE = rows(section(S3, "## T1.", "Full manual"))[1:]
DOSE = [dict(step=int(r[0]), name=r[1], macro=float(r[2]), pc=[float(x) for x in r[3:8]]) for r in _DOSE]
_LOO = rows(section(S3, "Leave-one-group-out", "## T2."))[1:]
LOO = [(r[0], float(r[1]), float(r[2])) for r in _LOO]
DOSE_CI = [float(x) for x in re.findall(NUM, section(S3, "Full manual − v1 scope", "\n"))[1:]]

_SL = rows(section(S3, "## T2.", "EEG+EOG+EMG (+transitions)"))[1:]
SLEEP_LADDER = {r[0]: dict(kappa=float(r[1]), stage=[float(x) for x in r[2:7]]) for r in _SL}


def within_rule(label):
    line = [l for l in S3.splitlines() if l.startswith(f"Same rule, {label} vs")][0]
    v = [float(x) for x in re.findall(NUM, line.split(":")[1])]
    return v[0], (v[1], v[2])


_SST = rows(section(S3, "Students (κ", "## T3."))[1:]


def sleep_student(inp, regime, teacher_, N):
    for r in _SST:
        if r[0] == inp and r[1] == regime and r[2] == teacher_ and r[3] == str(N):
            k = mean_sd(r[4]); kh = float(r[5]) if re.search(NUM, r[5]) else float("nan")
            return k, kh
    raise KeyError((inp, regime, teacher_, N))


_T3 = section(S3, "## T3.", "## T4.")
_ECGX = rows(section(_T3, "**ECG — normal", "Chapman, per diagnostic"))[1:]


def ecg_external(site, route):
    for r in _ECGX:
        if r[0].startswith(site) and r[1] == route:
            au = mean_sd(r[2]) if re.search(NUM, r[2]) else (float("nan"), 0.0)
            return dict(auroc=au, sens=float(r[3]), spec=float(r[4]))
    raise KeyError((site, route))


def ecg_external_ci(label):
    for r in _ECGX:
        if r[1].startswith(f"AUROC {label}"):
            v = [float(x) for x in re.findall(NUM, r[2])]
            return v[0], (v[1], v[2])
    raise KeyError(label)


_SUPER = rows(section(_T3, "| route | MI |", "**DR —"))[1:]
CHAPMAN_SUPER = {r[0]: [float(x) for x in r[1:5]] for r in _SUPER}


def img_external(mod, site, route):
    hdr = "**DR —" if mod == "dr" else "**SKIN —"
    blk = rows(section(_T3, hdr, "\n\n**" if mod == "dr" else "## T4."))[1:] if mod == "dr" else rows(section(_T3, hdr))[1:]
    for r in blk:
        if r[0].startswith(site) and r[1].startswith(route):
            return dict(metric=mean_sd(r[2]), auroc=float(r[3]) if re.search(NUM, r[3]) else float("nan"))
    raise KeyError((mod, site, route))


_T4 = rows(section(S3, "## T4.", "## T5."))[1:]


def rare3(site, code, feat="manual_features"):
    for r in _T4:
        if r[0] == site and r[1] == f"{code} [{feat}]":
            g = lambda c: mean_sd(c) if re.search(NUM, c) else (float("nan"), 0.0)
            return dict(n=int(r[2]), rule=float(r[3]), distil=g(r[4])[0], k10=g(r[5]), k50=g(r[6]),
                        transfer=g(r[8])[0], all=g(r[9])[0])
    raise KeyError((site, code))


_T7 = rows(section(S3, "## T7.", "## T8."))[1:]
ECG_READ = [dict(teacher=r[0], input=r[1], macro=float(r[3]), sens=float(r[4]), spec=float(r[5])) for r in _T7]

# ---------------------------------------------------------------- earlier protocol (already in the manuscript)
EARLIER = {
    "pubmed": dict(teacher=0.794, student=0.785, sup=0.836, metric="accuracy"),          # paper Table (WORK_SUMMARY §1)
    "medabs": dict(teacher=0.645, student=0.643, sup=0.625, metric="macro-F1"),           # paper Table (WORK_SUMMARY §1)
    "dr_resolution": {64: 0.341, 256: 0.546, 768: 0.670},                                 # PROJECT_STATE: fidelity @ neutral
}

if __name__ == "__main__":
    print(student("dr", "cnx_512", "zl", "qwen3vl", "ce", 0), teacher("dr", "qwen3vl"))
    print(DOSE[0], DOSE[-1], DOSE_CI, LOO[:2])
    print(SLEEP_LADDER.keys(), within_rule("+ EOG + chin EMG"))
    print(sleep_student("EEG only (cnn)", "zl", "mm", 0))
    print(ecg_external("Chapman", "sup"), ecg_external_ci("adapt − zl"))
    print(img_external("dr", "messidor", "teacher MedGemma"), img_external("skin", "isic", "sup"))
    print(rare3("chapman", "SBRAD"), rare_ptbxl("1AVB"))
    print(ECG_READ)
    print(endpoint("**dr: referable DR", "cnx_512 zl qwen3vl ce"))
