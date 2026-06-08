%% analyze_intel_noise.m
% Analyze phase noise from Intel 5300 .dat files using the validated
% read_bf_file.m parser. Compare with CYW43455 noise levels.
%
% Usage: Run in MATLAB from the CSI_FINAL directory.

clear; clc;

dataRoot = '../Ward_Hopmans_RUG_MECH_RP_AY_25_26/data/single_antenna';
datasets = dir(fullfile(dataRoot, 'data_*'));

results = table('Size', [0, 4], ...
    'VariableTypes', {'string','double','double','double'}, ...
    'VariableNames', {'Dataset','Packets','PhaseNoiseStd','MeanMagnitude'});

allDphase = [];

for i = 1:length(datasets)
    runDir = fullfile(dataRoot, datasets(i).name);
    rxFile = dir(fullfile(runDir, 'csi_rx_*.dat'));
    if isempty(rxFile), continue; end

    fprintf('Processing %s...\n', datasets(i).name);

    % Read using validated parser
    csi_trace = read_bf_file(fullfile(runDir, rxFile(1).name));

    nPkts = length(csi_trace);
    if nPkts < 10
        fprintf('  Only %d packets, skipping\n', nPkts);
        continue;
    end

    % Extract CSI for antenna 1, tx 1, all 30 subcarriers
    nSC = 30;
    csiMatrix = zeros(nPkts, nSC);

    for p = 1:nPkts
        csi = csi_trace(p).csi;
        if isempty(csi), continue; end
        % csi is (ntx x nrx x 30) complex matrix
        % Take antenna 1, tx 1
        sz = size(csi);
        if length(sz) == 3
            csiMatrix(p, :) = squeeze(csi(1, 1, :)).';
        elseif length(sz) == 2
            csiMatrix(p, :) = csi(1, :);
        end
    end

    % Phase per packet per subcarrier
    phases = angle(csiMatrix);

    % Inter-packet phase difference (wrapped)
    dphase = angle(exp(1i * diff(phases, 1, 1)));

    % Per-subcarrier noise std
    noisePerSC = std(dphase, 0, 1);
    noiseMedian = median(noisePerSC);
    noiseMean = mean(noisePerSC);

    % Magnitude
    magnitudes = abs(csiMatrix);
    meanMag = mean(magnitudes(:));

    fprintf('  Packets: %d, Phase noise: %.3f rad (median), Magnitude: %.1f\n', ...
        nPkts, noiseMedian, meanMag);

    results = [results; {string(datasets(i).name), nPkts, noiseMedian, meanMag}];

    % Collect center subcarrier dphase for histogram
    allDphase = [allDphase; dphase(:, 15)];
end

%% Summary
fprintf('\n=== Summary (%d datasets) ===\n', height(results));
fprintf('Intel 5300 phase noise: median=%.3f, range=[%.3f, %.3f] rad\n', ...
    median(results.PhaseNoiseStd), min(results.PhaseNoiseStd), max(results.PhaseNoiseStd));
fprintf('CYW43455 phase noise:   1.780 rad\n');
fprintf('Uniform[-pi,pi] limit:  %.3f rad\n', pi/sqrt(3));
fprintf('Ratio CYW/Intel:        %.1fx\n', 1.780 / median(results.PhaseNoiseStd));

%% Plot
figure('Position', [100 100 1200 500]);

% Panel 1: Histogram
subplot(1, 2, 1);
histogram(allDphase, 100, 'Normalization', 'pdf', 'FaceColor', [0.13 0.59 0.95], 'FaceAlpha', 0.7);
hold on;
x = linspace(-pi, pi, 200);
plot(x, ones(size(x))/(2*pi), 'r--', 'LineWidth', 2);  % uniform
% Gaussian fit
mu = mean(allDphase);
sigma = std(allDphase);
plot(x, (1/(sigma*sqrt(2*pi))) * exp(-0.5*((x-mu)/sigma).^2), 'g-', 'LineWidth', 2);
xlabel('Inter-packet phase difference (rad)');
ylabel('Probability density');
title(sprintf('Intel 5300 Phase Noise (std=%.2f rad, %d packets)', sigma, length(allDphase)));
legend('Intel 5300', 'Uniform[-\pi,\pi]', sprintf('Gaussian (\\sigma=%.2f)', sigma));
grid on;
xlim([-pi pi]);

% Panel 2: Comparison bar chart
subplot(1, 2, 2);
categories = {'Intel 5300', 'CYW43455', 'Uniform limit'};
values = [median(results.PhaseNoiseStd), 1.780, pi/sqrt(3)];
b = bar(values, 'FaceColor', 'flat');
b.CData = [0.13 0.59 0.95; 1.0 0.34 0.13; 0.62 0.62 0.62];
set(gca, 'XTickLabel', categories);
ylabel('Inter-packet phase noise std (rad)');
title('Phase Noise Comparison');
ylim([0 2.2]);
for k = 1:3
    text(k, values(k)+0.05, sprintf('%.3f', values(k)), 'HorizontalAlignment', 'center', 'FontSize', 11);
end
grid on;

sgtitle('Intel 5300 vs CYW43455: Phase Noise Characterisation');
saveas(gcf, 'intel_vs_cyw_noise.png');
saveas(gcf, 'intel_vs_cyw_noise.fig');
fprintf('\nFigure saved: intel_vs_cyw_noise.png\n');

% Save table
writetable(results, 'intel_noise_results.csv');
fprintf('Data saved: intel_noise_results.csv\n');

disp(results);
