## Commodity-WSR-Experimental

Capture scripts, analysis, and figure-generation code accompanying the MSc thesis *Towards a WiFi-CSI Localization Framework for Mobile Robots using Commodity Hardware* (W. Hopmans, RUG, 2026). The core C++ pipeline lives in the [WSR-Toolbox](https://github.com/baharhaghighat/Ward_Hopmans_RUG_MECH_RP_AY_25_26) repository; this repository holds the experimental wrapping.

### Layout

- `avular-robot/`: ROS2 capture and trajectory scripts for the Avular Origin One. `run_experiment.py` drives the robot in a circle while recording aligned odometry.
- `analysis/`: Python investigations of CYW43455 CSI quality: phase noise, forward-reverse products, cross-subcarrier coherence, Intel 5300 comparison. The `deep_investigation*.py` chain documents successive iterations that produced the thesis findings.
- `figures/`: Scripts that build the cornerstone figures in the thesis (Intel vs CYW43455 per-subcarrier comparison, dphase histograms, CFO static-period analysis, raw vs averaged dphase, estimator comparison, packet sweep, baseline validation, phase evolution).
- `batch/`: Dated batch drivers and config generators used to run the experiment campaigns on the toolbox (parameter sweeps, estimator comparisons, overnight runs). These call `./src/wsr` from the toolbox checkout.
- `matlab/`: Monte Carlo simulations (SNR and phase-noise sweeps) and MATLAB-side noise analysis. See `matlab/README.md` for the dependency on Dijkstra's framework.
- `cached_results/`: Pre-computed intermediate JSON/CSV outputs that the figure-building scripts read. Includes the Dataset V Bartlett run, the 17-dataset Intel per-subcarrier noise aggregate, the Bartlett/MUSIC/smoothed-MUSIC estimator comparison, the K=30 ablation summary, the I/Q convention analysis, the packet-sweep results, and the baseline-validation reproduction on the Sloot Intel datasets. Regeneratable by running the corresponding scripts on the raw data, included here to make the figure builders runnable standalone.

### Data

Measurement datasets are in the companion repository [Commodity-WSR-Data](https://github.com/WHopmans/Commodity-WSR-Data). Several scripts contain hardcoded paths to `/home/ward/WSR_Project/Ward_Hopmans_RUG_MECH_RP_AY_25_26/` for the toolbox checkout; adjust the `BASE` / `ROOT` variable near the top of each script for a different environment.

### Note on MAC addresses in cached results

The CYW43455 Pi pairs use placeholder logical device IDs (`00:00:00:00:00:aa`, `00:00:00:00:00:bb`) assigned by the bidirectional capture script. These are artificial, not real hardware MACs. In the baseline-validation and estimator-comparison JSONs, the original Intel 5300 MAC from Sloot's hardware has been anonymized to `00:00:00:00:00:cc`.
