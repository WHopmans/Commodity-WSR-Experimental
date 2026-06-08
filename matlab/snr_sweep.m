%% snr_sweep.m
% Simulate SAR beamforming at varying SNR levels to determine the
% minimum per-packet SNR required for reliable bearing estimation.
%
% Generates synthetic CSI for a known TX angle, adds noise, runs
% the Bartlett beamformer, and reports detection probability.
%
% This answers: "How much would CYW43455 phase noise need to improve
% for SAR-based AoA to work reliably?"
%
% No real data, Gazebo, or ROS required.

clear; clc;

%% CONFIGURATION 
trueAzimuth_deg = 43.2;          % GT azimuth (degrees)
trueAzimuth_rad = deg2rad(trueAzimuth_deg);

channel       = 157;              % WiFi channel
centerFreq    = (5000 + channel * 5) * 1e6;
lambda        = 3e8 / centerFreq;

% Trajectory: circular, matching 20260317 geometry
circleRadius  = 0.20;             % meters (r=0.2m group)
angularRate   = 0.25;             % rad/s
pktRate       = 540;              % packets/sec
totalTime     = 25;               % seconds (~1 full circle)

% Beamformer grid
nbeta  = 360;
ngamma = 90;
betaList  = linspace(-pi, pi, nbeta)';
gammaList = linspace(0, pi/2, ngamma);

% SNR sweep range (per-packet SNR in dB)
snrValues_dB = -40:2:20;

% Monte Carlo trials per SNR level
nTrials = 50;

% Noise model: 'gaussian' or 'uniform'
% Gaussian: standard complex AWGN (optimistic for CYW43455)
% Uniform: uniform random phase noise matching CYW43455 characteristics
noiseModel = 'gaussian';  % change to 'uniform' for CYW43455-like noise

% Subsampling (match experimental stride)
subsampleStride = 5;

% Detection threshold: peak within this many degrees of GT = "correct"
detectionThreshold_deg = 30;

%% GENERATE TRAJECTORY 
nPackets = round(pktRate * totalTime);
t = (0:nPackets-1)' / pktRate;
theta_traj = angularRate * t;  % angle along circle

% Robot positions (circular trajectory)
cx = 0;  % circle center
cy = circleRadius;
pos_x = cx + circleRadius * sin(theta_traj);  % starts at (0,0)
pos_y = cy - circleRadius * cos(theta_traj);

% Displacement from first position
dx = pos_x - pos_x(1);
dy = pos_y - pos_y(1);

% Beamformer inputs
rhoList   = sqrt(dx.^2 + dy.^2);
yawList   = atan2(dy, dx);
pitchList = zeros(nPackets, 1);  % flat surface

% Subsample (full circle coverage)
idx = 1:subsampleStride:nPackets;
rhoSub   = rhoList(idx);
yawSub   = yawList(idx);
pitchSub = pitchList(idx);
nUsed    = length(idx);

fprintf('Trajectory: %d packets, subsampled to %d (stride=%d)\n', ...
    nPackets, nUsed, subsampleStride);
fprintf('Circle: r=%.2fm, %.1f degrees of arc\n', ...
    circleRadius, rad2deg(theta_traj(end)));
fprintf('True azimuth: %.1f deg\n\n', trueAzimuth_deg);

%% GENERATE IDEAL CSI 
% The forward-reverse product phase for a source at trueAzimuth:
%   H_fwd * H_rev = exp(-j*4pi*R/lambda) * exp(+j*4pi*rho*cos(phi_TX-yaw)/lambda)
% The constant exp(-j*4pi*R/lambda) cancels in the beamformer.
% The position-dependent part has POSITIVE sign, matching the beamformer's
% steering vector exp(-j*K*d) so that a*h peaks at the correct angle:
%   P(beta) = |sum_m exp(-j*K*d(beta,m)) * exp(+j*K*d(phi_TX,m))|^2
%   peaks when d(beta,m) = d(phi_TX,m) -> beta = phi_TX

idealPhase = +4 * pi / lambda * rhoSub .* cos(trueAzimuth_rad - yawSub);
idealCSI = exp(1i * idealPhase);

%% SNR SWEEP 
fprintf('Running SNR sweep: %d levels x %d trials = %d beamformer runs\n', ...
    length(snrValues_dB), nTrials, length(snrValues_dB) * nTrials);

results = zeros(length(snrValues_dB), 4);  % [snr, median_error, detection_rate, mean_error]

for si = 1:length(snrValues_dB)
    snr_dB = snrValues_dB(si);
    snr_linear = 10^(snr_dB / 10);

    % Noise power: signal power is 1 (unit amplitude CSI)
    noisePower = 1 / snr_linear;
    noiseStd = sqrt(noisePower / 2);  % per real/imag component

    errors = zeros(nTrials, 1);

    for trial = 1:nTrials
        if strcmp(noiseModel, 'uniform')
            % Uniform random phase noise: preserves magnitude, corrupts phase
            % The noise level controls the phase std: at SNR = -inf, phase
            % is fully uniform [-pi, pi] (std = pi/sqrt(3) = 1.81 rad).
            % At higher SNR, the phase perturbation is smaller.
            % Model: h_noisy = |h_ideal| * exp(j * (angle(h_ideal) + phaseNoise))
            % where phaseNoise ~ Uniform[-maxPhase, +maxPhase]
            % maxPhase = pi means fully random (SNR = -inf equivalent)
            % Scale: noisePower maps to phase variance
            phaseStd = min(pi / sqrt(3), sqrt(noisePower) * pi / sqrt(3));
            maxPhase = phaseStd * sqrt(3);  % uniform on [-maxPhase, maxPhase]
            phaseNoise = maxPhase * (2 * rand(nUsed, 1) - 1);
            noisyCSI = abs(idealCSI) .* exp(1i * (angle(idealCSI) + phaseNoise));
        else
            % Complex Gaussian noise (standard AWGN model)
            noise = noiseStd * (randn(nUsed, 1) + 1i * randn(nUsed, 1));
            noisyCSI = idealCSI + noise;
        end

        % Run Bartlett beamformer (simple=false for 3D)
        [~, estAz, ~, ~, ~] = bartlett_AOA_estimator( ...
            noisyCSI, yawSub, pitchSub, rhoSub, lambda, ...
            betaList, gammaList, false);

        % Compute angular error
        err = estAz - trueAzimuth_deg;
        if err > 180, err = err - 360; end
        if err < -180, err = err + 360; end
        errors(trial) = abs(err);
    end

    detectionRate = mean(errors < detectionThreshold_deg) * 100;
    results(si, :) = [snr_dB, median(errors), detectionRate, mean(errors)];

    fprintf('  SNR=%+4d dB: median=%.1f deg, detect=%.0f%%, mean=%.1f deg\n', ...
        snr_dB, median(errors), detectionRate, mean(errors));
end

%% ========== MEASURED CYW43455 VALUES ==========
% From phase stability analysis (docs/20260317_experiment_results.md):
%   Inter-packet phase noise: 1.80 rad (uniform limit 1.81)
%   Expected geometric signal: ~0.004-0.019 rad/packet
%   Per-packet SNR: -40 to -53 dB (depending on trajectory speed)
cyw43455_snr_dB = -21;   % average from thesis Section 3.5
intel5300_snr_dB = 10;   % estimated from 2.9 deg median error

%% PLOT RESULTS 
figure('Position', [100 100 1200 500]);

% Panel 1: Median error vs SNR
subplot(1, 2, 1);
plot(results(:,1), results(:,2), 'b-o', 'LineWidth', 2, 'MarkerSize', 4);
hold on;
yline(30, 'r--', 'LineWidth', 1);
xline(cyw43455_snr_dB, 'Color', [0.8 0 0], 'LineWidth', 2, 'LineStyle', '--');
xline(intel5300_snr_dB, 'Color', [0 0.6 0], 'LineWidth', 2, 'LineStyle', '--');
text(cyw43455_snr_dB - 1, 150, 'CYW43455', 'Color', [0.8 0 0], ...
    'FontSize', 10, 'Rotation', 90, 'HorizontalAlignment', 'center');
text(intel5300_snr_dB - 1, 150, 'Intel 5300', 'Color', [0 0.6 0], ...
    'FontSize', 10, 'Rotation', 90, 'HorizontalAlignment', 'center');
xlabel('Per-packet SNR (dB)');
ylabel('Median AoA error (degrees)');
title('Beamformer Accuracy vs Per-Packet SNR');
ylim([0 180]);
grid on;
legend('Bartlett 3D (ntheta=90)', '30 deg threshold', 'Location', 'northeast');

% Panel 2: Detection probability vs SNR
subplot(1, 2, 2);
plot(results(:,1), results(:,3), 'b-o', 'LineWidth', 2, 'MarkerSize', 4);
hold on;
yline(90, 'r--', 'LineWidth', 1);
xline(cyw43455_snr_dB, 'Color', [0.8 0 0], 'LineWidth', 2, 'LineStyle', '--');
xline(intel5300_snr_dB, 'Color', [0 0.6 0], 'LineWidth', 2, 'LineStyle', '--');
text(cyw43455_snr_dB - 1, 50, 'CYW43455', 'Color', [0.8 0 0], ...
    'FontSize', 10, 'Rotation', 90, 'HorizontalAlignment', 'center');
text(intel5300_snr_dB - 1, 50, 'Intel 5300', 'Color', [0 0.6 0], ...
    'FontSize', 10, 'Rotation', 90, 'HorizontalAlignment', 'center');
xlabel('Per-packet SNR (dB)');
ylabel('Detection probability (%)');
title(sprintf('P(error < %d deg) vs SNR', detectionThreshold_deg));
ylim([0 100]);
grid on;

sgtitle(sprintf('SAR Bartlett: SNR Sensitivity (M=%d, stride=%d, r=%.2fm, noise=%s)', ...
    nUsed, subsampleStride, circleRadius, noiseModel), 'FontSize', 14);

% Save figure with noise model in filename
outName = sprintf('snr_sweep_%s', noiseModel);
saveas(gcf, [outName '.png']);
saveas(gcf, [outName '.fig']);
fprintf('\nFigure saved: %s.png\n', outName);

%% SAVE NUMERICAL RESULTS 
T = array2table(results, 'VariableNames', ...
    {'SNR_dB', 'Median_Error_deg', 'Detection_Rate_pct', 'Mean_Error_deg'});
writetable(T, [outName '.csv']);
fprintf('Data saved: %s.csv\n', outName);

%% KEY FINDINGS 
% Find the minimum SNR for 90% detection
idx90 = find(results(:,3) >= 90, 1, 'first');
if ~isempty(idx90)
    minSNR = results(idx90, 1);
    fprintf('\n=== KEY FINDING ===\n');
    fprintf('Minimum per-packet SNR for 90%% detection: %+d dB\n', minSNR);
    fprintf('CYW43455 operates at: %+d dB\n', cyw43455_snr_dB);
    fprintf('Gap to close: %d dB\n', cyw43455_snr_dB - minSNR);
    fprintf('This requires %.1fx improvement in phase stability.\n', ...
        10^((cyw43455_snr_dB - minSNR) / 20));
else
    fprintf('\n90%% detection not achieved in the tested SNR range.\n');
end
