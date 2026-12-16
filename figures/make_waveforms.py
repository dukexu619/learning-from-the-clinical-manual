import sys, numpy as np, wfdb
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import ecg_v2 as E
fs = 500
r1 = wfdb.rdrecord('00001_hr', pn_dir='ptb-xl/1.0.3/records500/00000').p_signal
r5 = wfdb.rdrecord('00005_hr', pn_dir='ptb-xl/1.0.3/records500/00000').p_signal
x1 = E._bandpass(r1.T, fs); strip = x1[1]
x = E._bandpass(r5.T, fs); r, _ = E._rpeaks(x, fs)
pre, post = int(0.45 * fs), int(0.60 * fs)
rb = r[(r - pre >= 0) & (r + post < x.shape[1])]
B = np.median(np.stack([x[:, k - pre:k + post] for k in rb]), 0)
v = np.abs(np.diff(B, axis=1)).sum(0); k = max(1, int(0.010 * fs)); v = np.convolve(v, np.ones(k) / k, mode="same")
lo, hi = np.percentile(v, 10), v[pre - int(0.1 * fs):pre + int(0.1 * fs)].max()
thr, w = lo + 0.05 * (hi - lo), max(2, int(0.016 * fs))
on = E._stay_below(v, pre, max(w, pre - int(0.14 * fs)), -1, thr, w)
off = E._stay_below(v, pre, min(len(v) - w, pre + int(0.20 * fs)), 1, thr, w)
ii = B[1] - np.median(B[1, max(0, on - int(0.04 * fs)):on - int(0.01 * fs)])
pr, pa = E._pr_median_beat(ii, on, fs)
print('on', on, 'off', off, 'qrs ms', (off - on) * 2, 'pr', pr, 'nbeats', len(rb))
np.save('/tmp/strip.npy', strip); np.savez('/tmp/beat2.npz', ii=ii, on=on, off=off, pr=pr, fs=fs)

np.save('/tmp/ecg00005.npy', x.T)                      # band-passed 12-lead record 00005 (Fig. 3d)

# Example 30-s EEG/EOG epochs (Figs. 1, 4d): Sleep-EDF SC4001 (PhysioNet, ODC-By); N2 at 46,890 s, REM at 44,940 s
import mne
wfdb.dl_files('sleep-edfx', '/tmp/sedf', ['sleep-cassette/SC4001E0-PSG.edf'])
raw = mne.io.read_raw_edf('/tmp/sedf/sleep-cassette/SC4001E0-PSG.edf', preload=True, verbose='error')
ep = lambda t0: raw.copy().crop(t0, t0 + 30 - 0.01).get_data(picks=['EEG Fpz-Cz', 'EOG horizontal'])
np.savez('/tmp/sedf_epochs2.npz', rem=ep(44940), n2=ep(46890))
