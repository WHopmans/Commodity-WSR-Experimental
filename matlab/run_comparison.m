%% run_comparison.m
% Run the MATLAB Bartlett beamformer on the same data as the C++ pipeline
% to independently verify AoA estimation results.
%
% Usage: Set the parameters below, then run this script in MATLAB.
% No Gazebo, ROS, or Python required.

clear; clc;

%% CONFIGURATION 
% Path to the data (adjust for your MATLAB machine if different)
dataDir    = '../Ward_Hopmans_RUG_MECH_RP_AY_25_26/data/nexmon/20260317';
runNumbers = [6, 7, 8, 9, 10, 15, 16, 17, 20, 25];  % moving runs to test
dateStr    = '20260317';

% Ground truth TX position (in robot-local frame, same as C++ config)
tx_pos = [8.25, 7.76];  % [x, y] meters

% Beamformer settings
channel     = 157;          % WiFi channel
nfft        = 64;           % CYW43455 FFT size
nbeta       = 360;          % azimuth resolution
ngamma      = 90;           % elevation resolution
betaList    = linspace(-pi, pi, nbeta)';
gammaList   = linspace(0, pi/2, ngamma);

% Subcarrier map: indices into the 64-point FFT after fftshift
% These match the C++ generateSubcarrierMap (nexmon30)
scIndices = [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19, ...
             20,21,22,23,24,25,26,27,28,29,30,31,32,33,34]; % 1-indexed

% Subsampling (set >1 to reduce memory, matches C++ subsample_stride)
subsampleStride = 5;

%% RESULTS STORAGE 
results = table('Size', [length(runNumbers), 5], ...
    'VariableTypes', {'double','double','double','double','double'}, ...
    'VariableNames', {'Run','GT_az','MATLAB_az','CPP_az','MATLAB_error'});

%% PROCESS EACH RUN 
for ri = 1:length(runNumbers)
    runNum = runNumbers(ri);
    fprintf('\n=== Processing run_%d ===\n', runNum);

    %% Load CSI JSON
    jsonFile = fullfile(dataDir, sprintf('run_%d', runNum), ...
        sprintf('%s_csi_run_%d.json', dateStr, runNum));

    % Prefer pcap over JSON (pcap has kernel-accurate timestamps)
    pcapFile = strrep(jsonFile, '.json', '.pcap');
    usePcap = isfile(pcapFile);
    useJson = isfile(jsonFile);

    if ~usePcap && ~useJson
        fprintf('  No CSI file found, skipping\n');
        continue;
    end

    if usePcap
        %% PCAP LOADING 
        fprintf('  Loading pcap: %s\n', pcapFile);
        fid = fopen(pcapFile, 'r');

        % Global header (24 bytes)
        globalHeader = fread(fid, 24, 'uint8');

        % Read all packets
        csiSelfAll = [];
        csiPeerAll = [];
        timestampsAll = [];
        pktCount = 0;

        while ~feof(fid)
            % Packet header (16 bytes): ts_sec(4), ts_usec(4), incl_len(4), orig_len(4)
            pktHeader = fread(fid, 4, 'uint32');
            if length(pktHeader) < 4, break; end

            ts_sec = pktHeader(1);
            ts_usec = pktHeader(2);
            incl_len = pktHeader(3);

            % Read packet data
            pktData = fread(fid, incl_len, 'uint8');
            if length(pktData) < incl_len, break; end

            % UDP payload starts at byte 43 (1-indexed): 14 eth + 20 ip + 8 udp = 42
            if incl_len < 42 + 528, continue; end
            payload = pktData(43:end);

            % Self CSI: offset 12, 64 x uint32 (256 bytes)
            % Peer CSI: offset 272, 64 x uint32 (256 bytes)
            selfRaw = typecast(uint8(payload(13:268)), 'uint32');
            peerRaw = typecast(uint8(payload(273:528)), 'uint32');

            % Unpack I/Q from 32-bit words (SEEMOO convention: lower=Real, upper=Imag)
            selfCSI = zeros(1, nfft);
            peerCSI = zeros(1, nfft);
            for k = 1:nfft
                word = selfRaw(k);
                re = double(typecast(uint16(bitand(word, hex2dec('3FFF'))), 'int16'));
                im = double(typecast(uint16(bitand(bitshift(word, -16), hex2dec('3FFF'))), 'int16'));
                % Sign extend 14-bit to 16-bit
                if re >= 8192, re = re - 16384; end
                if im >= 8192, im = im - 16384; end
                selfCSI(k) = complex(re, im);

                word = peerRaw(k);
                re = double(typecast(uint16(bitand(word, hex2dec('3FFF'))), 'int16'));
                im = double(typecast(uint16(bitand(bitshift(word, -16), hex2dec('3FFF'))), 'int16'));
                if re >= 8192, re = re - 16384; end
                if im >= 8192, im = im - 16384; end
                peerCSI(k) = complex(re, im);
            end

            % Apply fftshift (matching C++ pcap reader)
            selfCSI = fftshift(selfCSI);
            peerCSI = fftshift(peerCSI);

            pktCount = pktCount + 1;
            csiSelfAll(pktCount, :) = selfCSI;
            csiPeerAll(pktCount, :) = peerCSI;
            timestampsAll(pktCount) = double(ts_sec) + double(ts_usec) * 1e-6;
        end
        fclose(fid);

        nPkts = pktCount;
        csiSelf = csiSelfAll;
        csiPeer = csiPeerAll;
        timestamps = timestampsAll(:);
        fprintf('  Packets: %d (pcap)\n', nPkts);

    else
        %% JSON LOADING 
        fprintf('  Loading JSON: %s\n', jsonFile);
        rawText = fileread(jsonFile);
        jsonData = jsondecode(rawText);

        meta = jsonData.meta;
        layout = 'interleaved_iq';
        if isfield(meta, 'csi_encoding') && isfield(meta.csi_encoding, 'layout')
            layout = meta.csi_encoding.layout;
        end

        iqSwap = false;
        if strcmp(layout, 'interleaved_re_im')
            iqSwap = true;
        end

        packets = jsonData.channel_packets;
        if isstruct(packets) && isscalar(packets)
            fnames = fieldnames(packets);
            nPkts = length(fnames);
        else
            error('Unexpected channel_packets format');
        end

        fprintf('  Packets: %d, layout: %s\n', nPkts, layout);

        csiSelf = zeros(nPkts, nfft);
        csiPeer = zeros(nPkts, nfft);
        timestamps = zeros(nPkts, 1);

        for p = 1:nPkts
            pkt = packets.(fnames{p});
            timestamps(p) = pkt.timestamp;

            rawBytes = matlab.net.base64decode(pkt.csi_self_iq_b64);
            iq = typecast(uint8(rawBytes), 'int16');
            for k = 1:nfft
                re_idx = 2*(k-1) + 1;
                im_idx = 2*(k-1) + 2;
                if iqSwap
                    csiSelf(p, k) = complex(double(iq(im_idx)), double(iq(re_idx)));
                else
                    csiSelf(p, k) = complex(double(iq(re_idx)), double(iq(im_idx)));
                end
            end

            rawBytes = matlab.net.base64decode(pkt.csi_peer_iq_b64);
            iq = typecast(uint8(rawBytes), 'int16');
            for k = 1:nfft
                re_idx = 2*(k-1) + 1;
                im_idx = 2*(k-1) + 2;
                if iqSwap
                    csiPeer(p, k) = complex(double(iq(im_idx)), double(iq(re_idx)));
                else
                    csiPeer(p, k) = complex(double(iq(re_idx)), double(iq(im_idx)));
                end
            end
        end
    end

    %% Load odometry CSV
    odomFile = fullfile(dataDir, sprintf('run_%d', runNum), ...
        sprintf('%s_odometry_run_%d.csv', dateStr, runNum));
    fprintf('  Loading odom: %s\n', odomFile);

    odomData = readtable(odomFile);
    odom_t = odomData.sec + odomData.nanosec * 1e-9;
    odom_x = odomData.pos_x;
    odom_y = odomData.pos_y;
    odom_z = odomData.pos_z;

    %% Forward-reverse product (matching C++ getForwardReverseChannel2)
    % Use center subcarrier for the product (interpolated approach)
    % Select mapped subcarriers
    csiSelfMapped = csiSelf(:, scIndices);
    csiPeerMapped = csiPeer(:, scIndices);

    % Forward-reverse product per subcarrier
    csiProduct = csiSelfMapped .* csiPeerMapped;

    % Interpolate to single phase (matching preProcessBartlett.m approach)
    nSC = size(csiProduct, 2);
    hrList = zeros(nPkts, 1);
    for p = 1:nPkts
        phases = unwrap(angle(csiProduct(p, :)));
        coeffs = polyfit(1:nSC, phases, 1);
        interpPhase = polyval(coeffs, (nSC+1)/2);
        hrList(p) = mean(abs(csiProduct(p, :))) * exp(1i * interpPhase);
    end

    %% Interpolate odometry to CSI timestamps
    pos_x = interp1(odom_t, odom_x, timestamps, 'linear', 'extrap');
    pos_y = interp1(odom_t, odom_y, timestamps, 'linear', 'extrap');
    pos_z = interp1(odom_t, odom_z, timestamps, 'linear', 'extrap');

    %% Compute displacement from first position
    dx = pos_x - pos_x(1);
    dy = pos_y - pos_y(1);
    dz = pos_z - pos_z(1);

    yawList   = atan2(dy, dx);
    pitchList = atan2(dz, sqrt(dx.^2 + dy.^2));
    rhoList   = sqrt(dx.^2 + dy.^2 + dz.^2);

    %% Trim to moving packets (skip first/last static portions)
    thresh = 0.006;
    startIdx = find(abs(dx) > thresh | abs(dy) > thresh, 1, 'first');
    endIdx   = find(abs(dx - dx(end)) > thresh | abs(dy - dy(end)) > thresh, 1, 'last');
    if isempty(startIdx), startIdx = 1; end
    if isempty(endIdx), endIdx = nPkts; end

    %% Subsample
    idx = startIdx:subsampleStride:endIdx;
    fprintf('  Using %d packets (of %d moving, stride=%d)\n', ...
        length(idx), endIdx - startIdx + 1, subsampleStride);

    hrListSub   = hrList(idx);
    yawListSub  = yawList(idx);
    pitchListSub = pitchList(idx);
    rhoListSub  = rhoList(idx);

    %% Compute wavelength
    centerFreq = (5000 + channel * 5) * 1e6;  % Hz
    lambda = 3e8 / centerFreq;

    %% Run Bartlett beamformer (simple=true for 2D, false for 3D)
    [profile, az_angle, conf, az_angle2, conf2] = ...
        bartlett_AOA_estimator(hrListSub, yawListSub, pitchListSub, ...
        rhoListSub, lambda, betaList, gammaList, false);

    %% Compute GT azimuth
    mean_x = mean([pos_x(startIdx), pos_x(endIdx)]);
    mean_y = mean([pos_y(startIdx), pos_y(endIdx)]);
    gt_az = rad2deg(atan2(tx_pos(2) - mean_y, tx_pos(1) - mean_x));

    %% Load C++ result for comparison (if available)
    cpp_az = NaN;
    % Try to find stats JSON from an experiment
    for suffix = ["E2_sub5", "E2_trunc2000", "3D_2000pkt_ant_pos_realpos"]
        statsDir = fullfile(dataDir, sprintf('run_%d', runNum), ...
            sprintf('output_%s', suffix));
        statsFiles = dir(fullfile(statsDir, '*stats*.json'));
        if ~isempty(statsFiles)
            statsText = fileread(fullfile(statsDir, statsFiles(1).name));
            statsData = jsondecode(statsText);
            cpp_az = statsData.d_INFO_AOA_profile.Top_N_peaks.x1.estimated_azimuth;
            break;
        end
    end

    %% Report
    matlab_error = az_angle - gt_az;
    if matlab_error > 180, matlab_error = matlab_error - 360; end
    if matlab_error < -180, matlab_error = matlab_error + 360; end

    fprintf('  GT azimuth:     %7.1f deg\n', gt_az);
    fprintf('  MATLAB result:  %7.1f deg (error: %.1f)\n', az_angle, matlab_error);
    fprintf('  MATLAB peak 2:  %7.1f deg\n', az_angle2);
    if ~isnan(cpp_az)
        fprintf('  C++ result:     %7.1f deg\n', cpp_az);
    end

    results(ri, :) = {runNum, gt_az, az_angle, cpp_az, abs(matlab_error)};

    %% Save profile for visual comparison
    outDir = fullfile(dataDir, sprintf('run_%d', runNum), 'matlab_results');
    if ~exist(outDir, 'dir'), mkdir(outDir); end

    % Save profile CSV (same format as C++)
    writematrix(profile, fullfile(outDir, sprintf('matlab_profile_run_%d.csv', runNum)));

    % Plot
    fig = figure('Visible', 'off');
    imagesc(rad2deg(betaList), rad2deg(gammaList), profile');
    xlabel('Azimuth (degrees)');
    ylabel('Elevation (degrees)');
    title(sprintf('Run %d: MATLAB Bartlett (GT=%.1f, Est=%.1f)', ...
        runNum, gt_az, az_angle));
    colorbar;
    hold on;
    plot([gt_az gt_az], ylim, 'g--', 'LineWidth', 2);
    plot([az_angle az_angle], ylim, 'r--', 'LineWidth', 2);
    legend('', 'GT', 'Estimated');
    saveas(fig, fullfile(outDir, sprintf('matlab_profile_run_%d.png', runNum)));
    close(fig);
end

%% Summary
fprintf('\n=== COMPARISON SUMMARY ===\n');
disp(results);
fprintf('MATLAB median error: %.1f deg\n', median(results.MATLAB_error, 'omitnan'));

% Save results
writetable(results, fullfile(dataDir, 'matlab_comparison_results.csv'));
fprintf('Results saved to: %s\n', fullfile(dataDir, 'matlab_comparison_results.csv'));
