# Legacy scripts

Original analysis scripts, with the calculations unchanged (only comments and line endings tidied) so the
project presentation "Sip256c dataset ip1 ip5 + interpretations" can be reproduced.
Run them from inside `data/`, because they open the data files by bare name:

```bash
cd data && python ../legacy/sip256final_ip1.py
```

| Script | Data | Used for | Result when re-run |
|---|---|---|---|
| `sip256final_ip1.py` | IP1 | slides 2–3, 7–10 (IP1 spectra, fits, pseudosections) | 522 / 522 fitted, R² = 0.943 ("94 %" on slide 8) |
| `sip256c.py` | IP5 | slides 11–15 (IP5 fits and pseudosections) | 528 / 535 fitted, R² = 0.834 ("84 %" on slide 11) |
| `sip256cfinal_ip5.py` | IP5 | later variant of `sip256c.py` (no fit rejection) | 535 / 535 fitted, R² = 0.736 |
| `sip256c_parser.py` | raw SIP256C `.RES` files | reads the instrument's raw `.RES` files directly | needs `Schleiz-Profile4-*.RES`, which are not in this repo |

None of these scripts writes RES2DINV files. That converter is now
`scripts/sip_to_res2dinv.py`. See `../docs/notes.md` for known problems.
