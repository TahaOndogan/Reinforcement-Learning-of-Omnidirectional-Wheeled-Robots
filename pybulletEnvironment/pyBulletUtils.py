import numpy as np
import time

import pybullet as p

def create_obstacle(x, y, radius, height=1, substact_radius = 0.0, color = None):
    """
    Parameter
    ----------

    substact_radius : float, optional
        environment creates the obstacles such that the rover is assumed to be point 
        (Thus the obstacle radius is r_obs + r_rover to handle collisions) In visualization substract r_rover. The default is 0.3.

    
    
    """
    print("This function is deprecated")
    if color is None:
        color = np.random.rand(4)
        color[3] = 1
    

    visual_shape_id = p.createVisualShape(
        shapeType = p.GEOM_MESH,
        fileName="objects\\chair.obj",
        meshScale = np.asarray([0.02, 0.02, 0.02]) * radius,
        visualFrameOrientation = p.getQuaternionFromEuler([np.pi/2, 0, 0]),
        rgbaColor= color
    )

    
    collision_shape_id = p.createCollisionShape(
        shapeType = p.GEOM_CYLINDER,
        radius = radius - substact_radius,
        height=height
    )
    body_id = p.createMultiBody(
        baseMass=0,  # static object
        baseCollisionShapeIndex=collision_shape_id,
        baseVisualShapeIndex=visual_shape_id,
        basePosition=[x, y, height / 2]  # center at the base
    )
    return body_id    

# Function to create a cylinder
def create_cylinder(x, y, radius, height=1, substact_radius = 0.3):
    """
    Parameter
    ----------

    substact_radius : float, optional
        environment creates the obstacles such that the rover is assumed to be point 
        (Thus the obstacle radius is r_obs + r_rover to handle collisions) In visualization substract r_rover. The default is 0.3.

    """
    visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_CYLINDER,
        radius= radius - substact_radius,
        length=height,
        rgbaColor=[0.1, 0.1, 0.1, 0.5]  # black
    )
    collision_shape_id = p.createCollisionShape(
        shapeType=p.GEOM_CYLINDER,
        radius=radius - substact_radius,
        height=height
    )
    body_id = p.createMultiBody(
        baseMass=0,  # static object
        baseCollisionShapeIndex=collision_shape_id,
        baseVisualShapeIndex=visual_shape_id,
        basePosition=[x, y, height / 2]  # center at the base
    )
    return body_id

def create_body_from_stl(position, orientation):
    body_id = p.loadURDF("robotCADmodel\\rover.urdf")
    #body_id = p.loadURDF("R2D2.urdf")
    orientation = p.getQuaternionFromEuler(orientation)
    p.resetBasePositionAndOrientation(body_id, position, orientation)

    return body_id

# Function to create a marker at the goal position
def create_marker(pos, radius=0.1, color = [0, 1, 0, 1]):
    x = pos[0]
    y = pos[1]
    height = 10
    visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_CYLINDER,
        radius=0.1,
        length=height,
        rgbaColor= color
    )
    collision_shape_id = p.createCollisionShape(
        shapeType=p.GEOM_CYLINDER,
        radius=0.1,
        height=height,
    )
    body_id = p.createMultiBody(
        baseMass=0,  # static object
        baseCollisionShapeIndex=collision_shape_id,
        baseVisualShapeIndex=visual_shape_id,
        basePosition=[x, y, height/2]  # slightly above the ground
    )
    return body_id

def updateRoverState(roverId, state):
    rover_pos = np.append(state[:2], 0)
    orientation = p.getQuaternionFromEuler([0, 0, state[2] + np.pi/2]) # add this 90 degrees because of the stl files orientation
    p.resetBasePositionAndOrientation(roverId, rover_pos, orientation)

def updateCameraLocation(rover_pos, goal_pos):
    camera_distance = 5
    camera_pitch = -60

    
    los = goal_pos - rover_pos
    
    """
    if np.linalg.norm(los) < 5:
        return
    """
    camera_yaw =  (np.arctan2(los[1], los[0]) * 180 / np.pi - 90) - 20

    camera_target_position = np.append((rover_pos + goal_pos)/2, 0)
    p.resetDebugVisualizerCamera(camera_distance, camera_yaw, camera_pitch, camera_target_position)

def busy_wait_sleep(duration):
    start_time = time.perf_counter()
    while (time.perf_counter() - start_time) < duration:
        pass

time_indices = [0.00000000e+00, 2.19154065e-04, 8.76616261e-04, 1.97238659e-03,
       3.50646504e-03, 5.47885163e-03, 7.88954635e-03, 1.07385492e-02,
       1.40258602e-02, 1.77514793e-02, 2.19154065e-02, 2.65176419e-02,
       3.15581854e-02, 3.70370370e-02, 4.29541968e-02, 4.93096647e-02,
       5.61034407e-02, 6.33355249e-02, 7.10059172e-02, 7.91146176e-02,
       8.76616261e-02, 9.66469428e-02, 1.06070568e-01, 1.15932501e-01,
       1.26232742e-01, 1.36971291e-01, 1.48148148e-01, 1.59763314e-01,
       1.71816787e-01, 1.84308569e-01, 1.97238659e-01, 2.10607057e-01,
       2.24413763e-01, 2.38658777e-01, 2.53342099e-01, 2.68463730e-01,
       2.84023669e-01, 3.00021915e-01, 3.16458470e-01, 3.33333333e-01,
       3.33333333e-01, 3.50877193e-01, 3.68421053e-01, 3.85964912e-01,
       4.03508772e-01, 4.21052632e-01, 4.38596491e-01, 4.56140351e-01,
       4.73684211e-01, 4.91228070e-01, 5.08771930e-01, 5.26315789e-01,
       5.43859649e-01, 5.61403509e-01, 5.78947368e-01, 5.96491228e-01,
       6.14035088e-01, 6.31578947e-01, 6.49122807e-01, 6.66666667e-01,
       6.66666667e-01, 6.83541530e-01, 6.99978085e-01, 7.15976331e-01,
       7.31536270e-01, 7.46657901e-01, 7.61341223e-01, 7.75586237e-01,
       7.89392943e-01, 8.02761341e-01, 8.15691431e-01, 8.28183213e-01,
       8.40236686e-01, 8.51851852e-01, 8.63028709e-01, 8.73767258e-01,
       8.84067499e-01, 8.93929432e-01, 9.03353057e-01, 9.12338374e-01,
       9.20885382e-01, 9.28994083e-01, 9.36664475e-01, 9.43896559e-01,
       9.50690335e-01, 9.57045803e-01, 9.62962963e-01, 9.68441815e-01,
       9.73482358e-01, 9.78084593e-01, 9.82248521e-01, 9.85974140e-01,
       9.89261451e-01, 9.92110454e-01, 9.94521148e-01, 9.96493535e-01,
       9.98027613e-01, 9.99123384e-01, 9.99780846e-01, 1.00000000e+00]