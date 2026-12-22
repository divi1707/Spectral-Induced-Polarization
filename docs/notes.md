# Notes on the method and on the legacy scripts

Known issues in the original scripts in `legacy/`, and how the code in `sip_tools/`
differs. The legacy calculations are left as they were so the presentation can be
reproduced.

1. **Phase units.** `.phia` stores phase in radians, but the legacy fitting code
   calls `np.deg2rad()` on it as if it were degrees. That shrinks every phase
   by a factor of 57, so the fitted chargeability values are not physical.
2. **Cole-Cole form.** The legacy model is `1 + m/(1 + (iωτ)^c)`. The new code
   uses the Pelton form `ρ0[1 − m(1 − 1/(1 + (iωτ)^c))]`, where *m* is the
   usual chargeability between 0 and 1.
3. **"Accuracy".** The 94 % (IP1) and 84 % (IP5) on the slides are the R² of
   all observed vs. modelled phases, not an accuracy.
4. **Rising phase at high frequency.** Many spectra increase steadily up to the
   highest frequency, and their fitted τ ends up at the bounds. This is typical of
   electromagnetic (inductive/capacitive) coupling. Fit a narrower band
   (`--fmax 20` or lower), or add a coupling term, before reading τ as a
   grain/pore-size indicator.
5. **"Inversion" in `sip256final_ip1.py`.** It smooths the interpolated
   pseudosection with a Laplacian; it does not invert the data. For true
   resistivity/phase sections, invert the RES2DINV files, or use pyGIMLi/ResIPy.
6. **Pseudo-depth.** Depth is plotted as half the distance between the AB and MN
   midpoints. This is a display convention only.
7. **Derived properties.** The grain size, porosity and hydraulic conductivity
   formulas in the legacy code (`sqrt(D·τ)`, a weighted mix of normalised m and
   τ) are rough relative proxies, not calibrated petrophysical relations.
