%% phase_noise_sweep.m
% Sweep inter-packet phase noise std directly (radians).
% Compares Gaussian and uniform phase noise models on the same axis.
% This is more physically meaningful than SNR for phase-dominated systems.

clear; clc;

%% CONFIGURATION 
trueAzimuth_deg = 43.2;
trueAzimuth_rad = deg2rad(trueAzimuth_deg);

channel       = 157;
centerFreq    = (5000 + channel * 5) * 1e6;
lambda        = 3e8 / centerFreq;

circleRadius  = 0.20;
angularRate   = 0.25;
pktRate       = 540;
totalTime     = 25;

nbeta  = 360;
ngamma = 90;
betaList  = linspace(-pi, pi, nbeta)';
gammaList = linspace(0, pi/2, ngamma);

% Phase noise sweep: 0 to 2.0 rad std
phaseNoiseValues = 0:0.1:2.0;

nTrials = 50;
subsampleStride = 5;
detectionThreshold_deg = 30;

%% GENERATE TRAJECTORY 
nPackets = round(pktRate * totalTime);
t = (0:nPackets-1)' / pktRate;
theta_traj = angularRate * t;

cx = 0; cy = circleRadius;
pos_x = cx + circleRadius * sin(theta_traj);
pos_y = cy - circleRadius * cos(theta_traj);

dx = pos_x - pos_x(1);
dy = pos_y - pos_y(1);

rhoList   = sqrt(dx.^2 + dy.^2);
yawList   = atan2(dy, dx);
pitchList = zeros(nPackets, 1);

idx = 1:subsampleStride:nPackets;
rhoSub   = rhoList(idx);
yawSub   = yawList(idx);
pitchSub = pitchList(idx);
nUsed    = length(idx);

fprintf('Packets: %d, subsampled to %d\n', nPackets, nUsed);

%% IDEAL CSI 
idealPhase = +4 * pi / lambda * rhoSub .* cos(trueAzimuth_rad - yawSub);
idealCSI = exp(1i * idealPhase);

%% SWEEP 
results_gauss   = zeros(length(phaseNoiseValues), 4);
results_uniform = zeros(length(phaseNoiseValues), 4);

fprintf('Running phase noise sweep: %d levels x %d trials x 2 models\n\n', ...
    length(phaseNoiseValues), nTrials);

for si = 1:length(phaseNoiseValues)
    noiseStd = phaseNoiseValues(si);

    errors_g = zeros(nTrials, 1);
    errors_u = zeros(nTrials, 1);

    for trial = 1:nTrials
        % Gaussian phase noise: add complex noise that produces this phase std
        % Phase std of complex signal + AWGN: arctan(noise_amp / signal_amp)
        % For small noise: phase_std ≈ noise_amp. For large: saturates at pi/sqrt(3)
        if noiseStd > 0
            % Gaussian: add noise in complex domain
            % The amplitude that produces phase_std ≈ noiseStd (for noiseStd < ~1 rad)
            noiseAmp = noiseStd;  % approximation valid for moderate noise
            noise_g = noiseAmp * (randn(nUsed, 1) + 1i * randn(nUsed, 1)) / sqrt(2);
            noisyCSI_g = idealCSI + noise_g;
        else
            noisyCSI_g = idealCSI;
        end

        [~, estAz_g, ~, ~, ~] = bartlett_AOA_estimator( ...
            noisyCSI_g, yawSub, pitchSub, rhoSub, lambda, ...
            betaList, gammaList, false);

        err_g = estAz_g - trueAzimuth_deg;
        if err_g > 180, err_g = err_g - 360; end
        if err_g < -180, err_g = err_g + 360; end
        errors_g(trial) = abs(err_g);

        % Uniform phase noise: directly perturb phase
        if noiseStd > 0
            maxPhase = noiseStd * sqrt(3);  % uniform [-max, +max] with this std
            maxPhase = min(maxPhase, pi);   % cap at pi (fully random)
            phaseNoise = maxPhase * (2 * rand(nUsed, 1) - 1);
            noisyCSI_u = abs(idealCSI) .* exp(1i * (angle(idealCSI) + phaseNoise));
        else
            noisyCSI_u = idealCSI;
        end

        [~, estAz_u, ~, ~, ~] = bartlett_AOA_estimator( ...
            noisyCSI_u, yawSub, pitchSub, rhoSub, lambda, ...
            betaList, gammaList, false);

        err_u = estAz_u - trueAzimuth_deg;
        if err_u > 180, err_u = err_u - 360; end
        if err_u < -180, err_u = err_u + 360; end
        errors_u(trial) = abs(err_u);
    end

    det_g = mean(errors_g < detectionThreshold_deg) * 100;
    det_u = mean(errors_u < detectionThreshold_deg) * 100;

    results_gauss(si, :)   = [noiseStd, median(errors_g), det_g, mean(errors_g)];
    results_uniform(si, :) = [noiseStd, median(errors_u), det_u, mean(errors_u)];

    fprintf('  std=%.1f rad: Gauss med=%.1f det=%.0f%% | Uniform med=%.1f det=%.0f%%\n', ...
        noiseStd, median(errors_g), det_g, median(errors_u), det_u);
end

%% MEASURED VALUES 
intel_noise   = 0.9;   % from Intel 5300 analysis
cyw_noise     = 1.78;  % from CYW43455 characterisation
uniform_limit = pi / sqrt(3);  % 1.814 rad

%% PLOT 
figure('Position', [100 100 1200 500]);

% Panel 1: Median error
subplot(1, 2, 1);
plot(results_gauss(:,1), results_gauss(:,2), 'b-o', 'LineWidth', 2, 'MarkerSize', 4);
hold on;
plot(results_uniform(:,1), results_uniform(:,2), 'r-s', 'LineWidth', 2, 'MarkerSize', 4);
xline(intel_noise, 'Color', [0 0.6 0], 'LineWidth', 2, 'LineStyle', '--');
xline(cyw_noise, 'Color', [0.8 0 0], 'LineWidth', 2, 'LineStyle', '--');
yline(30, 'k--', 'LineWidth', 1);
text(intel_noise+0.03, 160, 'Intel', 'Color', [0 0.6 0], 'FontSize', 10);
text(cyw_noise+0.03, 160, 'CYW', 'Color', [0.8 0 0], 'FontSize', 10);
xlabel('Phase noise std (rad)');
ylabel('Median AoA error (degrees)');
title('Beamformer Accuracy vs Phase Noise');
legend('Gaussian', 'Uniform', 'Location', 'northwest');
ylim([0 180]); xlim([0 2.0]);
grid on;

% Panel 2: Detection rate
subplot(1, 2, 2);
plot(results_gauss(:,1), results_gauss(:,3), 'b-o', 'LineWidth', 2, 'MarkerSize', 4);
hold on;
plot(results_uniform(:,1), results_uniform(:,3), 'r-s', 'LineWidth', 2, 'MarkerSize', 4);
xline(intel_noise, 'Color', [0 0.6 0], 'LineWidth', 2, 'LineStyle', '--');
xline(cyw_noise, 'Color', [0.8 0 0], 'LineWidth', 2, 'LineStyle', '--');
yline(90, 'k--', 'LineWidth', 1);
text(intel_noise+0.03, 10, 'Intel', 'Color', [0 0.6 0], 'FontSize', 10);
text(cyw_noise+0.03, 10, 'CYW', 'Color', [0.8 0 0], 'FontSize', 10);
xlabel('Phase noise std (rad)');
ylabel('Detection probability (%)');
title(sprintf('P(error < %d deg) vs Phase Noise', detectionThreshold_deg));
legend('Gaussian', 'Uniform', 'Location', 'northeast');
ylim([0 100]); xlim([0 2.0]);
grid on;

sgtitle(sprintf('SAR Bartlett: Phase Noise Sensitivity (M=%d, stride=%d)', ...
    nUsed, subsampleStride));

saveas(gcf, 'phase_noise_sweep.png');
saveas(gcf, 'phase_noise_sweep.fig');
fprintf('\nFigure saved: phase_noise_sweep.png\n');

%% SAVE 
T_g = array2table(results_gauss, 'VariableNames', ...
    {'PhaseNoiseStd', 'Median_Error', 'Detection_Rate', 'Mean_Error'});
T_u = array2table(results_uniform, 'VariableNames', ...
    {'PhaseNoiseStd', 'Median_Error', 'Detection_Rate', 'Mean_Error'});
writetable(T_g, 'phase_noise_sweep_gaussian.csv');
writetable(T_u, 'phase_noise_sweep_uniform.csv');
fprintf('Data saved\n');

%% KEY FINDINGS 
fprintf('\n=== KEY FINDINGS ===\n');

% Find threshold for each model
for model = {'Gaussian', 'Uniform'}
    if strcmp(model{1}, 'Gaussian')
        res = results_gauss;
    else
        res = results_uniform;
    end
    idx90 = find(res(:,3) >= 90, 1, 'last');  % last point with >= 90% detection
    if ~isempty(idx90)
        fprintf('%s: 90%% detection up to %.1f rad phase noise\n', model{1}, res(idx90, 1));
    else
        fprintf('%s: 90%% detection never achieved\n', model{1});
    end
end
fprintf('Intel 5300 measured noise: %.1f rad\n', intel_noise);
fprintf('CYW43455 measured noise:   %.1f rad\n', cyw_noise);
