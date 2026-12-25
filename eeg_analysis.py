"""Exploratory EEG signal analysis, not a diagnostic tool."""
import numpy as np
import pandas as pd
from scipy.signal import welch

BANDS = {"Delta": (0.5,4), "Theta": (4,8), "Alpha": (8,13),
         "Beta": (13,30), "Gamma": (30,45)}

def analyze_signal(data, sfreq, names=None):
    """Input: channels x samples, in volts; PSD in V²/Hz."""
    data = np.atleast_2d(np.asarray(data, dtype=float))
    if data.ndim != 2 or not np.isfinite(data).all() or not np.isfinite(sfreq) or sfreq <= 90:
        raise ValueError("Finite EEG data and sampling rate above 90 Hz required.")
    if data.shape[0] == 0 or data.shape[1] < 4*sfreq:
        raise ValueError("At least four seconds of EEG required.")
    names = list(names) if names is not None else [f"CH{i+1}" for i in range(len(data))]
    if len(names) != len(data):
        raise ValueError("Channel names must match data.")
    f, psd = welch(data, fs=sfreq, nperseg=int(4*sfreq), axis=-1)
    rows = []
    for name, spectrum in zip(names, psd):
        powers = {}
        for band, (lo, hi) in BANDS.items():
            mask = (f >= lo) & (f < hi)
            powers[band] = float(spectrum[mask].sum() * (f[1]-f[0]))
        total = sum(powers.values())
        for band, power in powers.items():
            rows.append({"Channel":name, "Band":band, "Power_V2":power,
                         "Relative_Percent":100*power/total if total > 0 else np.nan})
    return f, psd, pd.DataFrame(rows)

def read_edf(path, max_seconds=60):
    """Read first segment of EEG channels only; review channel types and artifacts."""
    import mne
    if not 4 <= max_seconds <= 300:
        raise ValueError("Segment must be 4–300 seconds.")
    raw = mne.io.read_raw_edf(path, preload=False, infer_types=True, verbose="ERROR")
    try:
        picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
        if not len(picks):
            raise ValueError("No EEG channels found.")
        sfreq = raw.info["sfreq"]
        data = raw.get_data(picks=picks, stop=min(raw.n_times,int(max_seconds*sfreq)))
        names = [raw.ch_names[i] for i in picks]
        return data, sfreq, names
    finally:
        raw.close()

def plot_signal(data, sfreq, names):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10,4))
    n = min(data.shape[1], int(10*sfreq))
    ax.plot(np.arange(n)/sfreq, data[0,:n]*1e6)
    ax.set(xlabel="Seconds", ylabel="Amplitude (µV)", title=f"EEG: {names[0]}")
    fig.tight_layout()
    return fig

def plot_psd(f, psd):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10,4))
    mask = (f >= .5) & (f <= 45)
    ax.semilogy(f[mask], np.maximum(psd[:,mask].mean(axis=0)*1e12,1e-30))
    ax.set(xlabel="Frequency (Hz)", ylabel="Mean PSD (µV²/Hz)", title="Welch power spectrum")
    fig.tight_layout()
    return fig

if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edf", nargs="?")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output", default="results/eeg")
    args = parser.parse_args()
    if args.demo:
        sfreq=256
        t=np.arange(20*sfreq)/sfreq
        data=np.array([20e-6*np.sin(2*np.pi*10*t), 20e-6*np.sin(2*np.pi*20*t)])
        names=["Synthetic alpha","Synthetic beta"]
    elif args.edf:
        data,sfreq,names=read_edf(args.edf)
    else:
        parser.error("Provide an EDF file or --demo.")
    f,psd,table=analyze_signal(data,sfreq,names)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/"band_power.csv",index=False)
    plot_signal(data,sfreq,names).savefig(out/"signal.png",dpi=150)
    plot_psd(f,psd).savefig(out/"psd.png",dpi=150)
    print(table.to_string(index=False))
