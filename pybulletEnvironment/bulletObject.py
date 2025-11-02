import numpy as np
import time

import pybullet as p


class bulletObject:
    
    objIDs = []
    boxIDs = []
    obsScales = []
    
    presetObstacleTypes = {"chair" : {"scale": np.asarray([0.02, 0.02, 0.02]), "orientation":[np.pi/2, 0, 0], "transformation":0.75, "filename":"objects\\chair.obj"}}
    presetObstacleTypes["table"] = {"scale": np.asarray([0.013, 0.013, 0.013]), "orientation":[np.pi/2, 0, 0], "transformation":0.42, "filename":"objects\\table.obj"}
    presetObstacleTypes["vase"] = {"scale": np.asarray([8, 8, 8]), "orientation":[0, 0, 0], "transformation":0.0, "filename":"objects\\vase.obj"}
    
    
    @staticmethod
    def createObject(x, y, radius, height=0.1, substract_radius = 0.0, color = None, create_box = True, create_obj = True):
        
        obsType = bulletObject.assignObstacleFromRadius(radius)
        
        box_color = [0.1, 0.1, 0.1, 1]
        if create_obj:
            if color is None:
                color = np.random.rand(4)
                color[3] = 1
            box_color = [0.1, 0.1, 0.1, 0.5]
            
            visual_shape_id = p.createVisualShape(
                shapeType = p.GEOM_MESH,
                fileName = bulletObject.presetObstacleTypes[obsType]["filename"],
                meshScale = bulletObject.presetObstacleTypes[obsType]["scale"] * radius,
                visualFrameOrientation = p.getQuaternionFromEuler(bulletObject.presetObstacleTypes[obsType]["orientation"]),
                rgbaColor = color
            )
    
            
            collision_shape_id = p.createCollisionShape(
                shapeType = p.GEOM_CYLINDER,
                radius = radius - substract_radius,
                height=height
            )
            
            body_id = p.createMultiBody(
                baseMass=0,  # static object
                baseCollisionShapeIndex=collision_shape_id,
                baseVisualShapeIndex=visual_shape_id,
                basePosition=[x, y, height / 2]  # center at the base
            )
            
            bulletObject.obsScales.append(height/2),
            #bulletObject.obsScales.append(bulletObject.presetObstacleTypes[obsType]["transformation"])
            bulletObject.objIDs.append(body_id)
            
        if create_box:
            visual_shape_id = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius= radius - substract_radius,
            length=height,
            rgbaColor = box_color)
            
            collision_shape_id = p.createCollisionShape(
                shapeType=p.GEOM_CYLINDER,
                radius=radius - substract_radius,
                height=height)
            
            body_id = p.createMultiBody(
                baseMass=0,  # static object
                baseCollisionShapeIndex=collision_shape_id,
                baseVisualShapeIndex=visual_shape_id,
                basePosition=[x, y, height / 2])
        
        
 
            bulletObject.boxIDs.append(body_id)
        
    @staticmethod
    def assignObstacleFromRadius(radius):
        if radius < 1:
            return "vase"
        
        elif radius < 2:
            return "chair"
        
        else:
            return "table"
    