"""manual_rules.py - L2 DECISION layer: the manual's rule, in code (not a network).

Each rule takes an *evidence dict* of manual-named findings (produced by L1.5 in signal_findings.py,
whatever the backend) and returns (class_index, fired) where `fired` lists the criteria that triggered -
this is what makes the pseudo-label auditable (glass-box). The rule is decoupled from how the evidence was
measured, so classical/probe/proto backends all feed the SAME decision logic. Edit a threshold here and the
classifier's behaviour changes predictably with no retraining - the editability property in the framework.

Evidence convention: scalar findings are pool-percentiles in [0,1] (higher = more of that feature);
boolean findings are 0/1. Thresholds are manual/literature-anchored, not label-tuned.
"""
from __future__ import annotations

SLEEP_STAGES = ["W", "N1", "N2", "N3", "REM"]
ECG_SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]


def sleep_aasm_rule(ev: dict, thr: dict | None = None):
    """AASM single-channel staging tree over manual-named EEG/EMG cues (pool-percentile evidence).

    ev keys (each in [0,1]): delta, theta, alpha, sigma(spindle band), beta, spindle, tone(chin-EMG).
    Returns (stage_index, fired_criteria).
    """
    t = {"tone_wake": 0.70, "delta_n3": 0.85, "delta_n2": 0.60, "alpha_wake": 0.70,
         "alpha_wake_delta_max": 0.40, "beta_rem_max": 0.30, "rem_theta_min": 0.20}
    if thr:
        t.update(thr)
    d = ev.get("delta", 0.0); th = ev.get("theta", 0.0); a = ev.get("alpha", 0.0)
    be = ev.get("beta", 0.0); tone = ev.get("tone", 0.0)
    fired = []
    if tone >= t["tone_wake"]:
        fired.append("high chin-EMG tone -> Wake")
        return SLEEP_STAGES.index("W"), fired
    if d >= t["delta_n3"]:
        fired.append("delta in top decile -> N3 (slow-wave sleep)")
        return SLEEP_STAGES.index("N3"), fired
    if d >= t["delta_n2"]:
        fired.append("delta elevated above pool median -> N2")
        return SLEEP_STAGES.index("N2"), fired
    if a >= t["alpha_wake"] and d < t["alpha_wake_delta_max"]:
        fired.append("eyes-closed alpha with little delta -> quiet Wake")
        return SLEEP_STAGES.index("W"), fired
    if be < t["beta_rem_max"] and th > a and th >= t["rem_theta_min"]:
        fired.append("low fast activity, theta-leaning -> REM")
        return SLEEP_STAGES.index("REM"), fired
    fired.append("transitional (no dominant cue) -> N1")
    return SLEEP_STAGES.index("N1"), fired


def ecg_rule(ev: dict, thr: dict | None = None):
    """PTB-XL superclass rule over manual-named ECG findings. ev may mix booleans and [0,1] scores.

    ev keys: st_elev, st_dep, t_inv, q_path (infarct cues); pr_long, qrs_wide (conduction);
             lvh, atrial_enl (hypertrophy); territory (bool: change localizes to a coronary territory).
    Returns (super_index, fired_criteria). Order follows the manual's priority: MI > STTC > CD > HYP > NORM.
    """
    t = {"on": 0.5}
    if thr:
        t.update(thr)
    def is_on(k):
        return float(ev.get(k, 0.0)) >= t["on"]
    fired = []
    if is_on("st_elev") or (is_on("st_dep") and is_on("territory")) or is_on("q_path"):
        fired.append("ST elevation / territorial ST-T change / pathological Q -> MI")
        return ECG_SUPER.index("MI"), fired
    if is_on("st_dep") or is_on("t_inv"):
        fired.append("ST depression or T abnormality not meeting infarct -> STTC")
        return ECG_SUPER.index("STTC"), fired
    if is_on("pr_long") or is_on("qrs_wide"):
        fired.append("prolonged PR or wide QRS -> CD (conduction)")
        return ECG_SUPER.index("CD"), fired
    if is_on("lvh") or is_on("atrial_enl"):
        fired.append("high voltage / chamber enlargement -> HYP")
        return ECG_SUPER.index("HYP"), fired
    fired.append("no abnormal criterion fired -> NORM")
    return ECG_SUPER.index("NORM"), fired


RULES = {"sleep": (sleep_aasm_rule, SLEEP_STAGES), "ecg": (ecg_rule, ECG_SUPER)}


def _selftest():
    print("[selftest] manual_rules L2 ---")
    cases_sleep = [
        ({"delta": 0.9}, "N3"), ({"delta": 0.7}, "N2"), ({"tone": 0.8}, "W"),
        ({"alpha": 0.8, "delta": 0.1}, "W"), ({"theta": 0.5, "alpha": 0.1, "beta": 0.1}, "REM"),
        ({}, "N1"),
    ]
    for ev, exp in cases_sleep:
        i, fired = sleep_aasm_rule(ev)
        tag = "ok" if SLEEP_STAGES[i] == exp else "MISS"
        print(f"  [{tag}] sleep {ev} -> {SLEEP_STAGES[i]} (exp {exp}) | {fired[0]}")
    cases_ecg = [
        ({"st_elev": 1}, "MI"), ({"st_dep": 1, "territory": 1}, "MI"), ({"t_inv": 1}, "STTC"),
        ({"qrs_wide": 1}, "CD"), ({"lvh": 1}, "HYP"), ({}, "NORM"),
    ]
    for ev, exp in cases_ecg:
        i, fired = ecg_rule(ev)
        tag = "ok" if ECG_SUPER[i] == exp else "MISS"
        print(f"  [{tag}] ecg   {ev} -> {ECG_SUPER[i]} (exp {exp}) | {fired[0]}")


if __name__ == "__main__":
    _selftest()
