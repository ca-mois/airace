
function state_vector_flat = flattenState(state_struct, n_cells)
    
    % simulation features
    sim = state_struct.simulation;
    simulation_features = [
        sim.totalCells; sim.totalUEs; sim.simTime; sim.timeStep;
        sim.timeProgress; sim.carrierFrequency; sim.isd; sim.minTxPower;
        sim.maxTxPower; sim.basePower; sim.idlePower; sim.dropCallThreshold;
        sim.latencyThreshold; sim.cpuThreshold; sim.prbThreshold;
        sim.trafficLambda; sim.peakHourMultiplier
    ]; % Kích thước: [17 x 1]

    % network features
    net = state_struct.network;
    network_features = [
        net.totalEnergy; net.activeCells; net.avgDropRate; net.avgLatency;
        net.totalTraffic; net.connectedUEs; net.connectionRate;
        net.cpuViolations; net.prbViolations; net.maxCpuUsage;
        net.maxPrbUsage; net.kpiViolations; net.totalTxPower; net.avgPowerRatio
    ]; % Kích thước: [14 x 1]

    % Cell Features 
    
    cpuUsage_vec = zeros(1, n_cells);
    prbUsage_vec = zeros(1, n_cells);
    currentLoad_vec = zeros(1, n_cells);
    maxCapacity_vec = zeros(1, n_cells);
    numConnectedUEs_vec = zeros(1, n_cells);
    txPower_vec = zeros(1, n_cells);
    energyConsumption_vec = zeros(1, n_cells);
    avgRSRP_vec = zeros(1, n_cells);
    avgRSRQ_vec = zeros(1, n_cells);
    avgSINR_vec = zeros(1, n_cells);
    totalTrafficDemand_vec = zeros(1, n_cells);
    loadRatio_vec = zeros(1, n_cells);
    
    all_cell_ids = sort(cellfun(@(c) str2double(c(6:end)), fieldnames(state_struct.cells)));

    for i = 1:n_cells
        if i <= length(all_cell_ids)
            cell_id = all_cell_ids(i);
            cellKey = sprintf('cell_%d', cell_id);
            cell_data = state_struct.cells.(cellKey);
            
            % Gán giá trị, nếu NaN thì để là 0
            cpuUsage_vec(i) = getValue(cell_data, 'cpuUsage');
            prbUsage_vec(i) = getValue(cell_data, 'prbUsage');
            currentLoad_vec(i) = getValue(cell_data, 'currentLoad');
            maxCapacity_vec(i) = getValue(cell_data, 'maxCapacity');
            numConnectedUEs_vec(i) = getValue(cell_data, 'numConnectedUEs');
            txPower_vec(i) = getValue(cell_data, 'txPower');
            energyConsumption_vec(i) = getValue(cell_data, 'energyConsumption');
            avgRSRP_vec(i) = getValue(cell_data, 'avgRSRP', -140); % Dùng giá trị min nếu NaN
            avgRSRQ_vec(i) = getValue(cell_data, 'avgRSRQ', -20);
            avgSINR_vec(i) = getValue(cell_data, 'avgSINR', -10);
            totalTrafficDemand_vec(i) = getValue(cell_data, 'totalTrafficDemand');
            loadRatio_vec(i) = getValue(cell_data, 'loadRatio');
        end
    end
    
    % Ghép 12 mảng [1 x N] thành một mảng [1 x (12*N)]

    cell_features_vector = [
        cpuUsage_vec, prbUsage_vec, currentLoad_vec, maxCapacity_vec, ...
        numConnectedUEs_vec, txPower_vec, energyConsumption_vec, avgRSRP_vec, ...
        avgRSRQ_vec, avgSINR_vec, totalTrafficDemand_vec, loadRatio_vec
    ]; % Kích thước: [1 x 252]
    
    % Chuyển thành mảng cột
    cell_features_vector_col = cell_features_vector'; % Kích thước: [252 x 1]

    % Ghép tất cả lại 

    state_vector_col = [
        simulation_features;        % [17 x 1]
        network_features;           % [14 x 1]
        cell_features_vector_col    % [252 x 1]
    ]; 
    
    state_vector_flat = double(state_vector_col'); % Trả về [1 x 283]    
end

% Hàm phụ trợ 
function val = getValue(struct, fieldName, defaultVal)
    if nargin < 3
        defaultVal = 0; % Mặc định là 0 nếu NaN
    end
    
    if isfield(struct, fieldName)
        val = struct.(fieldName);
        if isempty(val) || isnan(val) || isinf(val)
            val = defaultVal;
        end
    else
        val = defaultVal;
    end
end

