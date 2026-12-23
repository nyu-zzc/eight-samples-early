"""Prepare the single saved example and the training-set spectra in Figure 1."""
import argparse
from pathlib import Path
import numpy as np
from scipy import signal, fft
from run import FS, read_trial_tensor, csv_write


def make(data, dest):
    dest.mkdir(exist_ok=True,parents=True)
    sos = signal.butter(4, (6,80), 'bandpass', fs=FS, output='sos')
    # S09, 12.25 Hz, fifth stored trial, fourth window. Average for display only.
    trial = read_trial_tensor(data, 9, False).reshape(12, 15, 8, -1)[7, 4]
    eeg = signal.sosfiltfilt(sos, trial, axis=-1).astype(np.float32)
    samples = np.arange(-8, FS)
    wave = eeg[:, 840 + samples].mean(axis=0)
    wave /= np.sqrt(np.mean(wave**2))
    csv_write(dest/'case.csv', [dict(sample=i, ms=i*1000/FS, eeg_rms=value)
                                 for i, value in zip(samples, wave)])
    # Acquisition labels 4 and 7 correspond to 11.75 and 12.25 Hz.
    spectra = []
    for sid in range(1,7):
        raw = read_trial_tensor(data,sid,False).reshape(12,15,8,-1)
        z = signal.sosfiltfilt(sos,raw[[4,7]],axis=-1).astype(np.float32)
        if sid == 1:
            # First channel. Average the second-window segment over trials,
            # then apply a single scale factor to the original and shifted views.
            trace = z[1,:,0,328:328+256+8].mean(axis=0)
            trace /= np.sqrt(np.mean(trace[:256]**2))
            csv_write(dest/'trace.csv',[dict(ms=i*1000/FS,nominal=trace[i],later=trace[i+8])
                                         for i in range(65)])
        x = z[:,:,:,72:72+4*FS].reshape(2,15,8,4,FS)
        spec = np.abs(fft.rfft(x,n=874,axis=-1)[...,10:120])
        scale = np.sqrt(np.mean(spec**2,axis=(2,4),keepdims=True)+1e-10)
        spectra.append((spec/scale).mean(axis=(1,2,3)))
    a,b = np.mean(spectra,axis=0)
    csv_write(dest/'spectra.csv',[dict(hz=(i+10)*FS/874,hz1175=a[i],hz1225=b[i]) for i in range(110)])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('results/signal'))
    args = p.parse_args()
    make(args.data,args.out)
