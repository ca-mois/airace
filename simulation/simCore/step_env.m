function [next_state_flat, reward, done, metrics] = step_env(action_array) 
    
    global g_cells g_ues g_simParams g_seed g_step g_n_cells g_cumulativeEnergy g_totalHandovers g_successfulHandovers g_kpiViolations g_episode; 

    fprintf('\n--- [Step %d] ---\n', g_step);
    
    for cellIdx = 1:g_n_cells
        powerRatio = action_array(cellIdx); 
        
        newTxPower = g_cells(cellIdx).minTxPower + powerRatio * (g_cells(cellIdx).maxTxPower - g_cells(cellIdx).minTxPower);
        
        if abs(newTxPower - g_cells(cellIdx).minTxPower) < 0.1
            fprintf('Step %d: Setting cell %d to minimum power (%.1f dBm)\n', g_step, cellIdx, newTxPower);
        else
            fprintf('Step %d: Adjusting cell %d power from %.1f to %.1f dBm\n', ...
                    g_step, cellIdx, g_cells(cellIdx).txPower, newTxPower);
        end
        
        g_cells(cellIdx).txPower = newTxPower;
    end
    
    
    currentTime = g_step * g_simParams.timeStep;

    g_ues = updateUEMobility(g_ues, g_simParams.timeStep, currentTime, g_seed);
    [g_ues, g_cells] = updateTrafficGeneration(g_ues, g_cells, currentTime, g_simParams);
    g_ues = updateSignalMeasurements(g_ues, g_cells, g_simParams.rsrpMeasurementThreshold, currentTime, g_seed);
    g_ues = handleDisconnectedUEs(g_ues, g_cells, g_simParams, g_simParams.timeStep, currentTime);
    g_cells = updateCellResourceUsage(g_cells, g_ues);
    g_ues = updateUEDropEvents(g_ues, g_cells, g_simParams.ueLogFile, currentTime);
    
    totalCurrentPower = 0;
    for cellIdx = 1:length(g_cells)
        totalCurrentPower = totalCurrentPower + g_cells(cellIdx).energyConsumption;
    end
    timeHours = g_simParams.timeStep / 3600;
    energyThisStep = (totalCurrentPower / 1000) * timeHours; 
    g_cumulativeEnergy = g_cumulativeEnergy + energyThisStep;
    
    [handoverEvents, g_ues] = checkHandoverEvents(g_ues, g_cells, currentTime, g_simParams, g_seed);
    
    for eventIdx = 1:length(handoverEvents)
        hoEvent = handoverEvents(eventIdx);
        targetCellIdx = find([g_cells.id] == hoEvent.cellTarget, 1);
        if ~isempty(targetCellIdx)
            g_totalHandovers = g_totalHandovers + 1;
            if hoEvent.hoSuccess
                g_successfulHandovers = g_successfulHandovers + 1;
            end
        else
            fprintf('Handover failed: Target cell %d is inactive\n', hoEvent.cellTarget);
            g_totalHandovers = g_totalHandovers + 1;
        end
    end
    
    
    energyMetrics = computeEnergySavingMetrics(g_ues, g_cells, g_simParams);
    
    
    DROP_CALL_THRESHOLD = g_simParams.dropCallThreshold;
    LATENCY_THRESHOLD = g_simParams.latencyThreshold;
    CPU_THRESHOLD = g_simParams.cpuThreshold;
    PRB_THRESHOLD = g_simParams.prbThreshold;
    
    DROP_CALL_WARNING = 0.9;
    LATENCY_WARNING = 45.0;
    CPU_WARNING = 85.0;
    PRB_WARNING = 85.0;
    
    PENALTY_WEIGHT_DROP_HARD = 200.0;
    PENALTY_WEIGHT_LATENCY_HARD = 5.0;
    PENALTY_WEIGHT_CPU_HARD = 5.0;
    PENALTY_WEIGHT_PRB_HARD = 5.0;
    
    PENALTY_WEIGHT_DROP_SOFT = 20.0;
    PENALTY_WEIGHT_LATENCY_SOFT = 1.0;
    PENALTY_WEIGHT_CPU_SOFT = 1.0;
    PENALTY_WEIGHT_PRB_SOFT = 1.0;
    
    current_energy = totalCurrentPower;
    current_connected_ues = energyMetrics.connectedUEs;
    current_drop_rate = energyMetrics.avgDropRate;
    current_latency = energyMetrics.avgLatency;
    current_cpu_usage = energyMetrics.maxCpuUsage;
    current_prb_usage = energyMetrics.maxPrbUsage;

    reward_energy = - (current_energy / (10 * max(current_connected_ues, 40)));

    drop_violation_soft = max(0, min(current_drop_rate, DROP_CALL_THRESHOLD) - DROP_CALL_WARNING);
    drop_violation_hard = max(0, current_drop_rate - DROP_CALL_THRESHOLD);
    penalty_drop = (-PENALTY_WEIGHT_DROP_SOFT * drop_violation_soft) + ...
                   (-PENALTY_WEIGHT_DROP_HARD * drop_violation_hard);

    latency_violation_soft = max(0, min(current_latency, LATENCY_THRESHOLD) - LATENCY_WARNING);
    latency_violation_hard = max(0, current_latency - LATENCY_THRESHOLD);
    penalty_latency = (-PENALTY_WEIGHT_LATENCY_SOFT * latency_violation_soft) + ...
                      (-PENALTY_WEIGHT_LATENCY_HARD * latency_violation_hard);
                      
    cpu_violation_soft = max(0, min(current_cpu_usage, CPU_THRESHOLD) - CPU_WARNING);
    cpu_violation_hard = max(0, current_cpu_usage - CPU_THRESHOLD);
    penalty_cpu = (-PENALTY_WEIGHT_CPU_SOFT * cpu_violation_soft) + ...
                  (-PENALTY_WEIGHT_CPU_HARD * cpu_violation_hard);
                  
    prb_violation_soft = max(0, min(current_prb_usage, PRB_THRESHOLD) - PRB_WARNING);
    prb_violation_hard = max(0, current_prb_usage - PRB_THRESHOLD);
    penalty_prb = (-PENALTY_WEIGHT_PRB_SOFT * prb_violation_soft) + ...
                  (-PENALTY_WEIGHT_PRB_HARD * prb_violation_hard);
                  
    penalty_power = 0;
    for cellIdx = 1:g_n_cells
        txPower_i = g_cells(cellIdx).txPower;
        min_power_i = g_cells(cellIdx).minTxPower;
        if txPower_i < min_power_i
            penalty_power = penalty_power + (txPower_i - min_power_i);
        end
    end

    reward = reward_energy + penalty_drop + penalty_latency + penalty_cpu + penalty_prb + penalty_power;
    
    metrics = struct();
    metrics.episode = g_episode;
    metrics.step = g_step;
    metrics.reward = reward;
    metrics.current_energy = totalCurrentPower; 
    metrics.currentconnected_ues = energyMetrics.connectedUEs;
    metrics.currentdrop_rate = energyMetrics.avgDropRate;
    metrics.currentlatency = energyMetrics.avgLatency;
    metrics.drop_penalty = penalty_drop;
    metrics.latency_penalty = penalty_latency;
    metrics.cpu_penalty = penalty_cpu;
    metrics.prb_penalty = penalty_prb;
    metrics.power_penalty = penalty_power;

    
    
    if mod(g_step, 10) == 0
        energyMetrics.time = currentTime;
        energyMetrics.totalEnergy = g_cumulativeEnergy;
        energyMetrics.instantaneousPower = totalCurrentPower;
        energyMetrics.totalHandovers = g_totalHandovers;
        energyMetrics.successRate = g_successfulHandovers / max(1, g_totalHandovers);
        
        logMsg = sprintf(['Step %d/%d: Total Energy: %.3f kWh, Total Current Power: %.1f kW, ', ...
               'Drop Rate: %.2f%%, Reward: %.2f, Latency: %.1f ms, CPU usage: %d cells, PRB usage: %d cells\n'], ...
                g_step, (g_simParams.simTime / g_simParams.timeStep), ...
                g_cumulativeEnergy, totalCurrentPower/1000, energyMetrics.avgDropRate, reward, ...
              energyMetrics.avgLatency, energyMetrics.cpuViolations, energyMetrics.prbViolations);

        fprintf('%s', logMsg);


        if energyMetrics.avgDropRate > g_simParams.dropCallThreshold
            fprintf('❌ Drop rate violation: %.2f%% > %.0f%%\n', energyMetrics.avgDropRate, g_simParams.dropCallThreshold);
            g_kpiViolations = g_kpiViolations + 1; 
        end
        if energyMetrics.avgLatency > g_simParams.latencyThreshold
            fprintf('❌ Latency violation: %.1f ms > %.0f ms\n', energyMetrics.avgLatency, g_simParams.latencyThreshold);
            g_kpiViolations = g_kpiViolations + 1; 
        end
        if energyMetrics.cpuViolations > 0
            fprintf('❌ CPU usage violations: %d cells > %.0f%% (Max: %.1f%%)\n', energyMetrics.cpuViolations, g_simParams.cpuThreshold, energyMetrics.maxCpuUsage);
            g_kpiViolations = g_kpiViolations + energyMetrics.cpuViolations; 
        end
        if energyMetrics.prbViolations > 0
            fprintf('❌ PRB usage violations: %d cells > %.0f%% (Max: %.1f%%)\n', energyMetrics.prbViolations, g_simParams.prbThreshold, energyMetrics.maxPrbUsage);
            g_kpiViolations = g_kpiViolations + energyMetrics.prbViolations; 
        end
        if energyMetrics.maxCpuUsage == 0
            fprintf('No active cells detected\n');
            g_kpiViolations = g_kpiViolations + 1; 
        end
        if energyMetrics.maxPrbUsage == 0
            fprintf('No active cells detected\n');
            g_kpiViolations = g_kpiViolations + 1; 
        end
    end
    
    g_step = g_step + 1; 
    nextCurrentTime = g_step * g_simParams.timeStep;
   
    next_state_struct = createRLState(g_cells, g_ues, nextCurrentTime, g_simParams);    
    next_state_flat = flattenState(next_state_struct, g_n_cells); 
    done = (g_step >= g_simParams.simTime / g_simParams.timeStep);

end