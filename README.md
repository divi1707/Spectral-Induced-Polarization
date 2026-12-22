# SIP Cole-Cole analysis (SIP256C)

Processing tools for **spectral induced polarization (SIP)** data recorded with a
Radic Research **SIP256C** system: a converter to the **RES2DINV** data format and
a Cole-Cole (Pelton) fit of every phase spectrum, giving pseudosections of
chargeability *m*, relaxation time *τ* and frequency exponent *c*.

## Datasets

| Dataset | Electrodes | Spacing | Profile | Quadrupoles | Frequencies |
|---|---|---|---|---|---|
| `IP1_SIP256C` | 42 | 1 m | 0 to 41 m | 522 | 14 (0.156 Hz to 1 kHz) |
| `IP5_SIP256C` | 63 | 5 m | 25 to 335 m | 535 | 11 (0.156 Hz to 133 Hz) |

Each dataset has three text files: `.shm` (electrode positions and A B M N of each
reading), `.rhoa` (apparent resistivity, Ω·m) and `.phia` (phase, rad, stored as
a positive number). Rows of `.rhoa`/`.phia` follow the order in `.shm`; the first
row holds the frequencies. Details are in [`docs/data_format.md`](docs/data_format.md).

## Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Convert to RES2DINV

```bash
# lowest frequency (closest to DC): resistivity + phase as IP (mrad)
python scripts/sip_to_res2dinv.py data/IP1_SIP256C

# a chosen frequency
python scripts/sip_to_res2dinv.py data/IP5_SIP256C --freq 1.25

# one file per frequency, resistivity only
python scripts/sip_to_res2dinv.py data/IP5_SIP256C --all-freqs --no-ip
```

Files go to `outputs/res2dinv/` in RES2DINV's general array format (array type 11),
which works for any electrode layout. Open them in RES2DINV with File > Read data file.

## 2. Cole-Cole fit and pseudosections

```bash
python scripts/fit_colecole.py data/IP1_SIP256C --fmin 2 --fmax 100
python scripts/fit_colecole.py data/IP5_SIP256C --fmin 2 --fmax 100
```

Writes a CSV of fitted parameters per quadrupole and PNG pseudosections of *m*,
*τ*, *c* plus an observed-vs-model plot to `outputs/colecole/`. Spectra whose fit
RMSE is above 5 mrad are rejected (change with `--max-rmse`, `0` keeps all).

Current results (2 to 100 Hz band):

| Dataset | Fitted / total | R² of accepted fits |
|---|---|---|
| IP1 | 482 / 522 | 0.998 |
| IP5 | 364 / 535 | 0.995 |

## Repository layout

```
sip_tools/        reusable code: file readers, Cole-Cole model, RES2DINV writer
scripts/          command-line tools (convert, fit)
data/             SIP256C datasets IP1 and IP5
docs/             data format and notes on the method
legacy/           original analysis scripts used for the presentation
```

## The original scripts

`legacy/` keeps the scripts behind the project presentation, so the
slides can be reproduced. [`legacy/README.md`](legacy/README.md) says which
script produced which slide. The new code in `sip_tools/` fixes several problems
found in them; see [`docs/notes.md`](docs/notes.md).

## Reference

Pelton, W. H., Ward, S. H., Hallof, P. G., Sill, W. R., & Nelson, P. H. (1978).
Mineral discrimination and removal of inductive coupling with multifrequency IP.
*Geophysics*, 43(3), 588-609.

## License

Code: MIT (see `LICENSE`). The SIP256C field data (IP1 and IP5) is not
covered by this license and may not be reused without permission.
