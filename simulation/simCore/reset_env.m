% Reset môi trường về trạng thái ban đầu (cho episode mới)

function [initial_state_flat, n_cells, max_steps, n_ues] = reset_env(scenario_json_path)

    global g_cells g_ues g_simParams g_seed g_step g_sites g_n_cells g_cumulativeEnergy g_totalHandovers g_successfulHandovers g_kpiViolations g_episode; % Thêm mới

    % tải kịch bản
    g_simParams = loadScenarioConfig(scenario_json_path); 
    g_seed = 42; 
    g_step = 1;  
    g_cumulativeEnergy = 0;
    g_totalHandovers = 0;
    g_successfulHandovers = 0;
    g_kpiViolations = 0; 
    
    % Thêm mới: Tăng biến đếm episode
    if isempty(g_episode)
        g_episode = 0;
    else
        g_episode = g_episode + 1;
    end
    
    % khởi tạo mạng
    g_sites = createLayout(g_simParams, g_seed); 
    g_cells = configureCells(g_sites, g_simParams); 
    
    if ~isfield(g_cells, 'frequency')
        for i = 1:length(g_cells)
            g_cells(i).frequency = g_simParams.carrierFrequency;
        end
    end
    
    g_ues = initializeUEs(g_simParams, g_cells, g_seed); 
    
    currentTime = 0; 
    
    g_ues = updateUEMobility(g_ues, g_simParams.timeStep, currentTime, g_seed);
    [g_ues, g_cells] = updateTrafficGeneration(g_ues, g_cells, currentTime, g_simParams);
    g_ues = updateSignalMeasurements(g_ues, g_cells, g_simParams.rsrpMeasurementThreshold, currentTime, g_seed);
    g_ues = handleDisconnectedUEs(g_ues, g_cells, g_simParams, g_simParams.timeStep, currentTime);
    g_cells = updateCellResourceUsage(g_cells, g_ues);
    
    if ~isfield(g_simParams, 'ueLogFile')
        g_simParams.ueLogFile = ''; 
    end
    g_ues = updateUEDropEvents(g_ues, g_cells, g_simParams.ueLogFile, currentTime);
    
    % lằm phẳng state    
    initial_state_struct = createRLState(g_cells, g_ues, currentTime, g_simParams);
    
    n_cells = g_simParams.numSites * g_simParams.numSectors;
   
    g_n_cells = n_cells; 
    
    initial_state_flat = flattenState(initial_state_struct, n_cells);
    
    max_steps = g_simParams.simTime / g_simParams.timeStep;
    n_ues = g_simParams.numUEs;
    
end
