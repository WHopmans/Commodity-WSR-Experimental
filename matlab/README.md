## MATLAB Monte Carlo

Standalone simulation and analysis scripts authored as part of this thesis. They are *not* the base MATLAB/Gazebo simulation framework; that framework is the work of B. Dijkstra (RUG, 2025) and is not included here.

### Files

- `phase_noise_sweep.m`: Monte Carlo sweep of inter-packet phase noise std (radians), Gaussian vs uniform models. Used in thesis §6.6.4.
- `snr_sweep.m`: Monte Carlo per-packet SNR sweep, 50 trials per level, with detection probability output.
- `run_comparison.m`: Runs the MATLAB Bartlett beamformer on the same data as the C++ pipeline, for independent verification.
- `analyze_intel_noise.m`: Per-subcarrier phase-noise analysis of Intel 5300 `.dat` files using the validated `read_bf_file.m` parser.

### Dependencies

`phase_noise_sweep.m`, `snr_sweep.m`, and `run_comparison.m` call helpers from Dijkstra's framework (`bartlett_AOA_estimator.m`, `csiCalc.m`, `channelFrequency.m`, etc.). Place these scripts alongside that framework to run them. `analyze_intel_noise.m` only requires `read_bf_file.m` from the Intel CSI Tool distribution.
