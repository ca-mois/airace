import numpy as np
import matlab.engine
import torch
import os
import sys
import json                         
from collections import deque
from datetime import datetime
project_dir = r"C:\Users\TGDD\Documents\MATLAB\SourceCode\energy_agent"
from state_normalizer import StateNormalizer
from models import Actor, Critic
if project_dir not in sys.path:
    sys.path.append(project_dir)
from transition import Transition, TransitionBuffer
from rl_agent import RLAgent


# ------------------------
# Start MATLAB engine
# ------------------------
eng = matlab.engine.start_matlab()

matlab_src_dir = r"C:\Users\TGDD\Documents\MATLAB\SourceCode"
eng.cd(matlab_src_dir, nargout=0)
eng.addpath(matlab_src_dir, nargout=0)
eng.addpath(r"C:\Users\TGDD\Documents\MATLAB\SourceCode\energy_agent", nargout=0)
eng.addpath(r"C:\Users\TGDD\Documents\MATLAB\SourceCode\simulation\simCore", nargout=0)
eng.addpath(r"C:\Users\TGDD\Documents\MATLAB\SourceCode\simulation\utils", nargout=0)
eng.addpath(r"C:\Users\TGDD\Documents\MATLAB\SourceCode\simulayion\scenarios", nargout=0)
eng.addpath(r"C:\Users\TGDD\Documents\MATLAB\SourceCode\simulation", nargout=0)
print("[INFO] MATLAB engine started successfully.")


# -------------------- Setup Simulation --------------------
scenarioInput = 'dense_urban'
simParams = eng.loadScenarioConfig(scenarioInput)
eng.workspace['simParams'] = simParams

# Optional: set random seed
seed = 42
eng.workspace['seed'] = seed

np.random.seed(seed)

# Initialize ES agent
# -------------------- Initialize MATLAB ES Agent --------------------


import matlab.engine
import time

def runLoop(eng, cells, ues, simParams, ESAgent, seed):
    """
    Python equivalent of MATLAB runLoop.m
    Uses MATLAB Engine for all MATLAB functions.
    ESAgent is a Python RL agent object.
    """

    simTime = float(simParams["simTime"])
    timeStep = float(simParams["timeStep"])
    numSteps = int(round(simTime / timeStep))

    print(f"Running energy saving simulation for {numSteps} steps...")

    simResults = {
        "handoverEvents": [],
        "energyMetrics": [],
        "cellStates": [],
        "ueTrajectories": [None] * numSteps,
    }

    totalHandovers = 0
    successfulHandovers = 0
    cumulativeEnergyConsumption = 0.0
    kpiViolations = 0

    # Python RL agent start
    ESAgent.start_scenario()

    for step in range(1, numSteps + 1):
        currentTime = step * timeStep

        # MATLAB-side updates
        ues = eng.updateUEMobility(ues, timeStep, currentTime, seed)
        ues, cells = eng.updateTrafficGeneration(ues, cells, currentTime, simParams, nargout=2)
        ues = eng.updateSignalMeasurements(ues, cells, simParams["rsrpMeasurementThreshold"], currentTime, seed)
        ues = eng.handleDisconnectedUEs(ues, cells, simParams, timeStep, currentTime)
        cells = eng.updateCellResourceUsage(cells, ues)
        ues = eng.updateUEDropEvents(ues, cells, simParams["ueLogFile"], currentTime)

        # Compute power usage
        totalCurrentPower = sum([cell["energyConsumption"] for cell in cells])
        timeHours = timeStep / 3600
        energyThisStep = (totalCurrentPower / 1000) * timeHours
        cumulativeEnergyConsumption += energyThisStep

        # Energy saving decision (MATLAB + Python agent)
        cells, ues = energySavingDecision(eng, cells, simParams, ues, ESAgent, currentTime)

        # Check handovers
        handoverEvents, ues = eng.checkHandoverEvents(ues, cells, currentTime, simParams, seed, nargout=2)

        for hoEvent in handoverEvents:
            totalHandovers += 1
            if hoEvent["hoSuccess"]:
                successfulHandovers += 1
            simResults["handoverEvents"].append(hoEvent)
            if simParams.get("handoverLogFile"):
                eng.logHandoverEvent(simParams["handoverLogFile"], currentTime, hoEvent)
            else:
                print(f"Handover at {currentTime:.1f}s: UE {hoEvent['ueId']} -> cell {hoEvent['cellTarget']}")

        # Capture UE state
        ueState = eng.captureUEState(ues, currentTime)
        simResults["ueTrajectories"][step - 1] = ueState

        # Every 10 steps: compute and log metrics
        if step % 10 == 0:
            energyMetrics = eng.computeEnergySavingMetrics(ues, cells, simParams)
            energyMetrics["time"] = currentTime
            energyMetrics["totalEnergy"] = cumulativeEnergyConsumption
            energyMetrics["instantaneousPower"] = totalCurrentPower
            energyMetrics["totalHandovers"] = totalHandovers
            energyMetrics["successRate"] = successfulHandovers / max(1, totalHandovers)
            simResults["energyMetrics"].append(energyMetrics)

            logMsg = (f"Step {step}/{numSteps}: "
                      f"Total Energy: {cumulativeEnergyConsumption:.3f} kWh, "
                      f"Power: {totalCurrentPower/1000:.1f} kW, "
                      f"Drop: {energyMetrics['avgDropRate']:.2f}%")
            print(logMsg)
            if simParams.get("logFile"):
                eng.logToFile(simParams["logFile"], currentTime, logMsg)

            # KPI violations
            if energyMetrics["avgDropRate"] > simParams["dropCallThreshold"]:
                print(f"❌ Drop rate violation: {energyMetrics['avgDropRate']:.2f}% > {simParams['dropCallThreshold']:.0f}%")
                kpiViolations += 1
            if energyMetrics["avgLatency"] > simParams["latencyThreshold"]:
                print(f"❌ Latency violation: {energyMetrics['avgLatency']:.1f} > {simParams['latencyThreshold']:.0f}")
                kpiViolations += 1
            if energyMetrics["cpuViolations"] > 0:
                print(f"❌ CPU usage violations: {energyMetrics['cpuViolations']}")
                kpiViolations += energyMetrics["cpuViolations"]
            if energyMetrics["prbViolations"] > 0:
                print(f"❌ PRB usage violations: {energyMetrics['prbViolations']}")
                kpiViolations += energyMetrics["prbViolations"]

        # Save cell state
        cellParams = [
            {
                "id": c["id"],
                "cpuUsage": c["cpuUsage"],
                "prbUsage": c["prbUsage"],
                "energyConsumption": c["energyConsumption"],
            }
            for c in cells
        ]
        simResults["cellStates"].append({
            "time": currentTime,
            "cellParams": cellParams,
            "cumulativeEnergy": cumulativeEnergyConsumption,
        })

    # End of loop
    ESAgent.end_scenario()

    # Final metrics
    finalMetrics = eng.computeEnergySavingMetrics(ues, cells, simParams)
    simResults.update({
        "totalSimulationTime": simTime,
        "totalHandovers": totalHandovers,
        "finalSuccessRate": successfulHandovers / max(1, totalHandovers),
        "cells": cells,
        "ues": ues,
        "simParams": simParams,
        "finalEnergyConsumption": cumulativeEnergyConsumption,
        "finalDropRate": finalMetrics["avgDropRate"],
        "finalLatency": finalMetrics["avgLatency"],
        "kpiViolations": kpiViolations,
        "E_thisinh": cumulativeEnergyConsumption,
        "violated": kpiViolations > 0,
    })

    print("\n=== Energy Saving Simulation Results ===")
    print(f"Total Energy Consumption: {cumulativeEnergyConsumption:.3f} kWh")
    print(f"Final Active Cells: {finalMetrics['activeCells']}/{len(cells)}")
    print(f"Drop Rate: {finalMetrics['avgDropRate']:.2f}% (≤ {simParams['dropCallThreshold']}%)")
    print(f"Latency: {finalMetrics['avgLatency']:.1f} ms (≤ {simParams['latencyThreshold']} ms)")
    print(f"Handovers: {totalHandovers} (Success {simResults['finalSuccessRate']*100:.1f}%)")
    print("✅ All KPIs met successfully!" if kpiViolations == 0 else f"❌ {kpiViolations} KPI violations detected")

    # Update RL agent final state
    if ESAgent and ESAgent.isInitialized:
        finalState = eng.createRLState(cells, ues, simTime, simParams)
        if getattr(ESAgent, "lastState", None) is not None and getattr(ESAgent, "lastAction", None) is not None:
            ESAgent.updateAgent(ESAgent.lastState, ESAgent.lastAction, finalState, True)

    print("✅ Simulation completed.")
    return simResults



def energySavingDecision(cells, simParams, ues, ESAgent, eng, currentTime=0):
    print('Running Energy Saving xApp decision with power control...')

    prevState = []
    if ESAgent and getattr(ESAgent, 'isInitialized', False) and getattr(ESAgent, 'lastState', None):
        prevState = ESAgent.lastState

    # Gọi hàm MATLAB tạo state
    currentState = eng.createRLState(cells, ues, float(currentTime), simParams)

    if ESAgent and getattr(ESAgent, 'isInitialized', False):
        # Gọi Python agent để chọn action
        actions = ESAgent.getAction(currentState, currentTime)

        for cell in cells:
            cell_id = cell['id']
            action_field = f'cell_{cell_id}_power_ratio'

            if action_field in actions:
                power_ratio = actions[action_field]
                min_tx = cell['minTxPower']
                max_tx = cell['maxTxPower']
                new_tx = min_tx + power_ratio * (max_tx - min_tx)
                prev_tx = cell['txPower']
                cell['txPower'] = new_tx

                if new_tx <= min_tx + 1:
                    log_msg = f"Step {currentTime}/{simParams['simTime']}: RL Agent: Setting cell {cell_id} to minimum power ({new_tx:.1f} dBm)\n"
                    print(log_msg)
                    if simParams.get('agentLogFile'):
                        eng.logToFile(simParams['agentLogFile'], float(currentTime), log_msg)
                elif abs(new_tx - prev_tx) >= 0.001:
                    log_msg = f"Step {currentTime}/{simParams['simTime']}: RL Agent: Adjusting cell {cell_id} power from {prev_tx:.1f} to {new_tx:.1f} dBm\n"
                    print(log_msg)
                    if simParams.get('agentLogFile'):
                        eng.logToFile(simParams['agentLogFile'], float(currentTime), log_msg)

        # Gọi updateAgent nếu có prevState
        if prevState:
            newState = eng.createRLState(cells, ues, float(currentTime), simParams)
            isDone = (currentTime >= simParams['simTime'])
            ESAgent.updateAgent(prevState, ESAgent.lastAction, newState, isDone)

    else:
        print('RL Agent not initialized. Skipping power adjustment.')

    # Trả về cells, ues
    return cells, ues

# Lấy ESAgent vào workspace MATLAB
eng.workspace['ESAgent'] = ESAgent

# Gọi method setTrainingMode từ MATLAB workspace
eng.eval("ESAgent.setTrainingMode(true);", nargout=0)



# Create logs folder if not exists
if not os.path.exists('logs'):
    os.mkdir('logs')

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
simParams['logFile'] = f'logs/{timestamp}_energy_saving.log'
simParams['ueLogFile'] = f'logs/{timestamp}_ue.log'
simParams['cellLogFile'] = f'logs/{timestamp}_cell.log'
simParams['agentLogFile'] = f'logs/{timestamp}_agent.log'
simParams['handoverLogFile'] = f'logs/{timestamp}_handover.log'

print(f"Deployment: {simParams['deploymentScenario']}")
print(f"Sites: {simParams['numSites']}, Frequency: {simParams['carrierFrequency']/1e9:.1f} GHz, ISD: {simParams['isd']:.1f} m")

# -------------------- Create Network --------------------
# Gọi và giữ nguyên trong workspace MATLAB
eng.eval("sites = create_layout(simParams, {});", nargout=0)
eng.eval("cells = configure_cells(sites, simParams);", nargout=0)
eng.eval("ues = initialize_UEs(simParams, sites, {});".format(seed), nargout=0)

# Lấy handle object vào Python nếu cần
sites = eng.workspace['sites']
cells = eng.workspace['cells']
ues = eng.workspace['ues']

# -------------------- Run Simulation --------------------
num_episodes = 1
for ep in range(1, num_episodes + 1):
    print(f"=== Episode {ep} ===")
    sim_results = eng.run_loop(cells, ues, simParams, ESAgent, seed + ep)
