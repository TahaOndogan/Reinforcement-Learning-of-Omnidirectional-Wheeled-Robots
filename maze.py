import numpy as np
import matplotlib.pyplot as plt
import random

class Maze:
    def __init__(self, numObstacles, size_x, size_y, obstacle_safe_margin = 0.05, assign_velocities = False, assign_accelerations = False):
        self.obstacles = np.zeros((numObstacles,3))
        self.obstacle_velocities = np.zeros((numObstacles,2))
        self.obstacle_accelerations = np.zeros((numObstacles,2))
        self.obstacle_safe_margin = obstacle_safe_margin
        self.numObstacles = numObstacles
        
        self.size_x = size_x
        self.size_y = size_y
        self.size = (size_x + size_y)/2
        
        self.assign_velocities = assign_velocities
        self.assign_accelerations = assign_accelerations
        
        
        self.v_max = 0.3
        if self.numObstacles == 0:
            return

        for i in range(numObstacles):
            new_obstacle = np.asarray([random.uniform(-self.size_x, self.size_x), random.uniform(-self.size_y, self.size_y), random.uniform(self.size/30, self.size/10)]) 
            j = 0
            # TODO: This part checks, if there is collision between newly created obstacle with all previosly generated obstacles
            # slow. Must be fast
            while j < i:
                if np.linalg.norm(new_obstacle[:2] - self.obstacles[j,:2]) < new_obstacle[2] + self.obstacles[j,2] + self.obstacle_safe_margin:
                    # if collision with obstacle j (which is previously generated)
                    # then recreate obstacle i
                    new_obstacle = np.asarray([random.uniform(-self.size_x, self.size_x), random.uniform(-self.size_y, self.size_y), random.uniform(self.size/30, self.size/10)])
                    j = 0
                    continue
                j += 1
                
            self.obstacles[i] = new_obstacle
        
        
        
        if assign_velocities:
            self.obstacle_velocities = np.random.uniform(-self.v_max/np.sqrt(2), self.v_max/np.sqrt(2), (numObstacles, 2))
            zero_indices = np.random.choice(range(self.numObstacles), random.randint(0, self.numObstacles), replace = False)
            self.obstacle_velocities[zero_indices] = 0

        
        if assign_accelerations:
            self.obstacle_accelerations = np.random.uniform(-0.001, 0.001, (numObstacles, 2))
        
        
        self.save_traj = False
        self.traj = np.expand_dims(self.obstacles[:,:2], axis = 2)

        
    def moveObstacles(self, dt):
        if self.numObstacles == 0:
            return
        
        if self.assign_accelerations:
            self.obstacle_accelerations += np.random.normal(0.0, 0.001, (self.numObstacles, 2))
            self.obstacle_velocities += dt * self.obstacle_accelerations
            
            # limit max velocity
            velocities = self.obstacle_velocities.copy()
            mag_obstacle_velocities = np.linalg.norm(velocities, axis = 1)
            indices = mag_obstacle_velocities > self.v_max
            self.obstacle_velocities[indices,0] = velocities[indices,0] * self.v_max/mag_obstacle_velocities[indices]
            self.obstacle_velocities[indices,0] = velocities[indices,0] * self.v_max/mag_obstacle_velocities[indices]
            
            
        self.obstacles[:,:2] += dt * self.obstacle_velocities 
        collided_indices = self.obstacleCollision()
        self.evadeObstacle(collided_indices)
        
        if self.save_traj:
            self.traj = np.concatenate((self.traj, np.expand_dims(self.obstacles[:,:2], 2)),2)
        
    def getObstacleStates(self):
        return np.hstack((self.obstacles, self.obstacle_velocities))
        
    def get_obstacles(self):
        return self.obstacles
    
    
    def obstacleCollision(self):
        
        if self.numObstacles == 0:
            return []
        
        obstacles = self.obstacles[:,:2]
        radii = self.obstacles[:,2]
        
        # Find distance matrix
        # https://jaykmody.com/blog/distance-matrices-with-numpy/
        x2 = np.sum(obstacles**2, axis = 1)
        y2 = np.sum(obstacles**2, axis = 1)
        xy = obstacles @ obstacles.T
        x2 = x2.reshape(-1, 1)
        dists = np.sqrt(x2 - 2*xy + y2 + 1e-6)
        
        radii_sum = radii.reshape(-1, 1) + radii
        collisions = dists - radii_sum < self.obstacle_safe_margin
        collisions = np.logical_and(collisions, np.logical_not(np.eye(radii.shape[0])))
        collisions = collisions.nonzero()
        collisions = np.vstack((collisions[0], collisions[1])).T
        
        collisions = collisions[:collisions.shape[0]//2]
        return collisions
    
    def evadeObstacle(self, collided_indices):
        """
        Obstacles also evade each other (or collide, but do not pass across)
        """
        if len(collided_indices) == 0:
            return
        for i in range(len(collided_indices)):
            v1 = self.obstacle_velocities[collided_indices[i, 0]]
            v2 = self.obstacle_velocities[collided_indices[i, 1]]
            r =  self.obstacles[collided_indices[i, 1], :2] - self.obstacles[collided_indices[i, 0], :2]
            r = r/np.linalg.norm(r)
            
            v1_n =  np.dot(v1, r) * r
            v2_n = np.dot(v2, r) * r
            v1_t = v1 - v1_n
            v2_t = v2 - v2_n
            
            if np.dot(v1_n - v2_n, r) < 0:
                return
            
            v1_new = v1_t + v2_n
            v2_new = v2_t + v1_n
            
            self.obstacle_velocities[collided_indices[i, 0]] = v1_new
            self.obstacle_velocities[collided_indices[i, 1]] = v2_new
            
        # side collisions, if colliding with sides, bounce back (keep the obstacles inside the maze)
        indices =  self.obstacles[:,0] > self.size_x
        self.obstacle_velocities[indices, 0] = - np.abs(self.obstacle_velocities[indices, 0])
        
        indices =  self.obstacles[:,0] < -self.size_x
        self.obstacle_velocities[indices, 0] = np.abs(self.obstacle_velocities[indices, 0])
        
        indices =  self.obstacles[:,1] > self.size_y
        self.obstacle_velocities[indices, 1] = - np.abs(self.obstacle_velocities[indices, 1])
        
        indices =  self.obstacles[:,1] < -self.size_y
        self.obstacle_velocities[indices, 1] = np.abs(self.obstacle_velocities[indices, 1])