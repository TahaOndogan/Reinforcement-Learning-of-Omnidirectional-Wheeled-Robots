import sys
import os

# Add parent directory to the system path
sys.path.append(os.path.abspath('..'))

from environment import environment
from RL import RLAgent

import pybullet as p
import pybullet_data
import numpy as np
import time
import random

from pyBulletUtils import create_cylinder, create_marker, create_body_from_stl,\
    updateRoverState, updateCameraLocation, time_indices, busy_wait_sleep, create_obstacle
from bulletObject import bulletObject


def play(agent, numObstacles = 3, epsilon = 0.1, device = "cpu", create_box = True, create_obj = True):
    # Initialize PyBullet simulation
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, 0)
    
    planeId = p.loadURDF("plane.urdf")
    
    env = environment()
    observation = env.reset(size_x = 2,
                            size_y = 1.5,
                            numObstacles = numObstacles,
                            max_step = 128,
                            assign_velocities = True,
                            assign_accelerations = False,)[0]
    

 
    # create rover object
    roverId = create_body_from_stl(np.append(env.rover.state[:2], 0), [0,0,env.rover.state[2]])

    # Set camera position and orientation
    camera_distance = 1
    camera_yaw = 70
    camera_pitch = -25
    camera_target_position = np.append(env.rover.state[:2], 0)
    p.resetDebugVisualizerCamera(camera_distance, camera_yaw, camera_pitch, camera_target_position)

    # Enable debug visualizer camera control with mouse
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
    p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
    # Run the simulation for a while with a delay
    terminal = False
    score = 0
    maxStep = 500
    t = 0
        
    create_marker(env.goal_state)
    
    
    obstacles = env.maze.obstacles
    

    # Create actual obstacles using the Nx3 matrix
    for obstacle in obstacles:
        x_center, y_center, radius = obstacle
        bulletObject.createObject(x_center, y_center, radius, create_box = create_box, create_obj = create_obj) 

    time.sleep(5)
    while (not terminal) and t < maxStep: 
        
        obstacles_old = env.maze.getObstacleStates()
        old_rover_state = env.rover.state
        
        #action = agent.getAction(observation, epsilon, check_collision_flag, device)    
        action = 10
        
        if t >= 10:
            action = 0
        
        step = env.step(action)
        observation = step[0]
        reward = step[1]
        terminal = step[2]
        
        
        obstacles = env.maze.getObstacleStates()
        rover_state = env.rover.state

        T = 100
        dt = 1/T
        #env.render()
        time_old = time.time() 
        for n in range(T):
            
            #hitboxes
            for idx in range(len(obstacles)):
                if idx >= len(bulletObject.boxIDs):
                    break
                obsId = bulletObject.boxIDs[idx]
                position = np.append((obstacles[idx, :2] - obstacles_old[idx, :2]) * n *dt + obstacles_old[idx, :2], 0.05)
                orientation = p.getQuaternionFromEuler([0, 0, 0])
                p.resetBasePositionAndOrientation(obsId, position, orientation)
            
            

            # actual objects
            for idx in range(len(obstacles)):
                if idx >= len(bulletObject.objIDs):
                    break
                obsId = bulletObject.objIDs[idx]
                position = np.append((obstacles[idx, :2] - obstacles_old[idx, :2]) * n *dt + obstacles_old[idx, :2], obstacles[idx,2]* bulletObject.obsScales[idx])
                #position = np.append((obstacles[idx, :2] - obstacles_old[idx, :2]) * n *dt + obstacles_old[idx, :2], 1.1)
                orientation = p.getQuaternionFromEuler([0, 0, 0])
                p.resetBasePositionAndOrientation(obsId, position, orientation)

            
            intermediate_position = (rover_state - old_rover_state) * time_indices[n] + old_rover_state
            updateRoverState(roverId, intermediate_position)

            camera_yaw = updateCameraLocation(rover_pos = intermediate_position[:2], goal_pos = env.goal_state)
            #busy_wait_sleep(0.005)
            busy_wait_sleep(0.001)
            p.stepSimulation()
        
        t += 1
        score += reward

    print("Final Score is: ", score)
    time.sleep(1)
    # Disconnect the simulation
    p.disconnect()
    
random.seed(10)
np.random.seed(10)

state_dim = 2
action_dim = 11

agent = RLAgent(state_dim, action_dim, hidden_dim = 64, dueling = True)
#agent.loadQNet("..\\models\\model_obstacles_best.pt", strict = True)

play(agent, 0, epsilon = 0, create_box = True, create_obj = False)