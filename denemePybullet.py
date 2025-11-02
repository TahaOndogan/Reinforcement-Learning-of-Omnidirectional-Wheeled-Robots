from environment import environment
from occupancyGridEnvironment import occupancyGridEnvironment

import pybullet as p
import pybullet_data
import numpy as np
import time

# Initialize PyBullet simulation
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)


env = environment()
_, _, terminal = env.reset(initial_state = np.asarray([-15, -15, 0.0]), goal_state = np.asarray([5.5, 8.5]), size = 20, numObstacles = 10)
while terminal:
    _, _, terminal = env.reset(initial_state = np.asarray([0.5, 0.5, 0.0]), goal_state = np.asarray([5.5, 1.5]), size = 20, numObstacles = 10)
env.render()

agent_state, goal_state, grid, discretization, size = env.getOccupancyGrid(discretization = 2)
gridEnv = occupancyGridEnvironment(agent_state, goal_state, grid, discretization, size) 
gridEnv.render()


# Function to create a cylinder
def create_cylinder(x, y, radius, height=1):
    visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_CYLINDER,
        radius=radius,
        length=height,
        rgbaColor=[0.1, 0.1, 0.1, 0.8]  # black
    )
    collision_shape_id = p.createCollisionShape(
        shapeType=p.GEOM_CYLINDER,
        radius=radius,
        height=height
    )
    body_id = p.createMultiBody(
        baseMass=0,  # static object
        baseCollisionShapeIndex=collision_shape_id,
        baseVisualShapeIndex=visual_shape_id,
        basePosition=[x, y, height / 2]  # center at the base
    )
    return body_id


# Function to create a marker at the goal position
def create_marker(pos, radius=0.3, color = [1, 0, 0, 1]):
    x = pos[0]
    y = pos[1]
    visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=radius,
        rgbaColor= color
    )
    collision_shape_id = p.createCollisionShape(
        shapeType=p.GEOM_SPHERE,
        radius=radius
    )
    body_id = p.createMultiBody(
        baseMass=0,  # static object
        baseCollisionShapeIndex=collision_shape_id,
        baseVisualShapeIndex=visual_shape_id,
        basePosition=[x, y, radius]  # slightly above the ground
    )
    return body_id

# Example Nx3 matrix
obstacles = env.maze.obstacles

# Create cylinders using the Nx3 matrix
for obstacle in obstacles:
    x_center, y_center, radius = obstacle
    create_cylinder(x_center, y_center, radius)

# Set camera position and orientation
camera_distance = 30
camera_yaw = 50
camera_pitch = -35
camera_target_position = [0, 0, 0]
p.resetDebugVisualizerCamera(camera_distance, camera_yaw, camera_pitch, camera_target_position)


create_marker(env.goal_state, color = [0, 1, 0, 1])
create_marker(env.agent.state[:2], color = [0, 0, 1, 1])

# Enable debug visualizer camera control with mouse
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)

# Run the simulation for a while with a delay
for _ in range(240*15):
    p.stepSimulation()
    time.sleep(1./240.)  # 240 Hz simulation

# Disconnect the simulation
p.disconnect()
