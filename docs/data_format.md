# Data formats

## `.shm`: geometry

```
42                 number of electrodes
# x y z
0   0   0          one line per electrode (metres); electrode numbers start at 1
...
522                number of readings
# a b m n
1   2   3   4      current electrodes A B, potential electrodes M N
...
0                  trailing block (empty)
```

This is the "unified data format" used by BERT / pyGIMLi.

## `.rhoa` and `.phia`: spectra

```
0.156  0.312  0.625 ... 1000      first row: frequencies (Hz)
307.41 306.92 306.37 ... 291.0    one row per reading, same order as .shm
```

* `.rhoa`: apparent resistivity in Ω·m.
* `.phia`: phase angle in **radians**, stored with the sign flipped so normal
  polarisation is positive (0.0036 means a phase of −3.6 mrad).
* IP5 contains a few `nan` values; the tools skip them.

## RES2DINV output (`scripts/sip_to_res2dinv.py`)

General array format, one frequency per file:

```
<title>
1                    unit electrode spacing
11                   general array
0                    non-specific sub-type
Type of measurement (0=app. resistivity,1=resistance)
0                    apparent resistivity
522                  number of readings
1                    x = true horizontal distance
1                    IP present
Phase Angle
mrad
0.156,0.156          frequency line
4 xA zA xB zB xM zM xN zN rhoa phase_mrad
...
0 0 0 0 0
```

If RES2DINV refuses the IP header lines on your version, export with `--no-ip`
for a resistivity-only file, or adjust the frequency line, which differs between
RES2DINV releases.
