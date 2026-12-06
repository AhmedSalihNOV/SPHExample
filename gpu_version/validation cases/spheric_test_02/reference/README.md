# SPHERIC Test 02 reference data

`marin_exp_200hz.csv` is resampled onto a uniform 200 Hz grid (`t ∈ [0, 6.0] s`, 1,201 rows)
from the official SPHERIC Test 02 archive (`SPHERIC_Test2.zip` -> `test_case_2_exp_data.xls`,
MARIN experiment by Kleefsman et al., *J. Comput. Phys.* 206, 2005).

Columns:
- `time_s`: elapsed time since gate release [s]
- `P1_pa` .. `P4_pa`: pressure on box impact front face (`x = 2.3955 m`, `y = 0.4745 m`, `z = 0.021, 0.061, 0.101, 0.141 m`) [Pa]
- `P5_pa` .. `P8_pa`: pressure on box top face (`z = 0.161 m`, `y = 0.4745 m`, `x = 2.4165, 2.4565, 2.4965, 2.5365 m`) [Pa]
- `H1_m` .. `H4_m`: water column elevation on tank centerline `y = 0.50 m` at `x = 1.732, 2.228, 2.724, 0.582 m` [m]
