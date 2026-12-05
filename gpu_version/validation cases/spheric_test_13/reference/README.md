# SPHERIC Test 13 official reference data

Source: [SPHERIC Test 13 — 2-D wave interaction with perforated breakwaters](https://www.spheric-sph.org/tests/test-13)
(D. Meringolo & F. Aristodemo; experimental data from Chen, Li & Teng, *Coastal Engineering* 54(1), 2007; coupled diffusive SPH reference from Aristodemo et al., *Math. Probl. Eng.*, 2015).

Files verified in [sha256.toml](sha256.toml):

- `Delta_P_EXPERIMENTAL_breakwater_n1.dat`, `Delta_P_EXPERIMENTAL_breakwater_n2.dat`:
  Experimental dynamic wave pressure `ΔP` (kPa) vs elevation `z` (m) on the `FRONT FACE`, `FRONT INNER WALL`, and `REAR INNER WALL`.
- `Delta_P_SPH_breakwater_n1.txt`, `Delta_P_SPH_breakwater_n2.txt`:
  Reference coupled-diffusive SPH dynamic pressure profiles (`× 10` converts their plotted spatial-offset values to kPa).
