%file này sai :v

function [episode_metrics] = get_episode_metrics()

    
    global g_cells g_ues g_simParams g_cumulativeEnergy g_totalHandovers g_successfulHandovers g_kpiViolations g_episode g_step; 
    finalMetrics = computeEnergySavingMetrics(g_ues, g_cells, g_simParams);    
    kpiViolations = g_kpiViolations; 
    
    if finalMetrics.avgDropRate > g_simParams.dropCallThreshold
        kpiViolations = kpiViolations + 1;
    end
    if finalMetrics.avgLatency > g_simParams.latencyThreshold
        kpiViolations = kpiViolations + 1;
    end
    if finalMetrics.cpuViolations > 0
        kpiViolations = kpiViolations + finalMetrics.cpuViolations;
    end
    if finalMetrics.prbViolations > 0
        kpiViolations = kpiViolations + finalMetrics.prbViolations;
    end 
    
    % trả về Python
    episode_metrics = struct();
    episode_metrics.episode = g_episode;
    episode_metrics.total_steps = g_step; 
    episode_metrics.total_energy_consumption = g_cumulativeEnergy;
    episode_metrics.kpi_violations = kpiViolations;
    episode_metrics.drop_rate = finalMetrics.avgDropRate;
    episode_metrics.latency = finalMetrics.avgLatency;
    episode_metrics.cpu_violations = finalMetrics.cpuViolations;
    episode_metrics.prb_violations = finalMetrics.prbViolations;
    episode_metrics.active_cells = finalMetrics.activeCells;
    episode_metrics.total_handovers = g_totalHandovers;
    episode_metrics.success_handovers = g_successfulHandovers;
    
end