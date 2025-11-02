from agent import Agent
from maze import Maze

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
import cv2

import time

class environment:
    def __init__(self):
        self.collision_reward = -100
        self.goal_reward = 100
        self.max_dist_reward = -100
        self.max_step_reward = -100
        self.terminated = True
        self.current_step = 0
        self.numObstacles = None
        self.size = None
        self.size_x = None
        self.size_y = None
        self.maze = None
        self.close_distance_penalty_threshold = 0.4
        
        self.state_dim = 5
        
        
    
    def getState(self):
        goal_pos = self.goal_state.copy() 
        rover_pos = self.rover.state[:2]
        rover_angle = self.rover.state[2]

        
        obstacle_states = self.maze.get_obstacles().copy()

        if self.noisy_observations:
            rover_pos += np.random.normal(0, self.size/100, rover_pos.shape)                         # rover position noise
            rover_angle += np.random.normal(0, np.pi/50, rover_angle.shape) 
        
        
        state = self.rayCast()[:,:2]

        # Push the newly observed state into augmented state 
        self.push2AugmentedState(state.reshape(-1))
        
        augmented_state = self.augmentedState.copy().reshape(-1)
        
        state = np.concatenate((goal_pos, rover_pos, np.asarray(rover_angle).reshape(-1), augmented_state))
        return state
    

    def reset(self, initial_state = None,
              goal_state = None, 
              size_x = 2,
              size_y = 1.5,
              numObstacles = 0,
              max_step = 100,
              N = 3,
              assign_velocities = False,
              assign_accelerations = False,
              noisy_observations = False,
              action_noise = False,
              lidar_resolution = 45):
        

        self.lidar_resolution = lidar_resolution
        
        self.terminated = True
        self.noisy_observations = noisy_observations
        self.action_noise = action_noise
        
        
        self.size_x = size_x
        self.size_y = size_y
        
        
        self.size = (self.size_x + self.size_y)/2
        self.observable_distance = 1 # max observed meters 
        
        self.N = N
        
        
        # States from most previous N timesteps
        self.augmentedState = np.zeros((self.N, self.lidar_resolution*2)) 
        
        
        while self.terminated:
            # if the user does not specify initial rover or goal positions, assign randomly
            if initial_state is None:
                initial_state = np.concatenate((np.random.uniform(-self.size_x-0.2, self.size_x+0.2, 1), np.random.uniform(-self.size_y-0.2, self.size_y+0.2, 1), 0*np.ones(1)))
            if goal_state is  None:
                goal_state = np.concatenate((np.random.uniform(-self.size_x-0.2, self.size_x+0.2, 1), np.random.uniform(-self.size_y-0.2, self.size_y+0.2, 1)))
    
            self.numObstacles = numObstacles
            
            #initialize maze
            self.maze = Maze(numObstacles = numObstacles, size_x = self.size_x, size_y = self.size_y, assign_velocities = assign_velocities, assign_accelerations = assign_accelerations)
            
            self.rover = Agent(initial_state)
            self.goal_state = goal_state
            
            #check goal state is not colliding with anything in a margin or rover state is not in collision
            self.terminated = self.checkCollision(goal_state, margin = 0.05) or self.checkCollision(self.rover.state, margin = 0.25)

            
            #if you cannot finish in max_step steps, game over
            self.current_step = 0
            self.max_step = max_step
            
            #TODO: investigate this margin
            if self.isGoal(self.rover.state, 0.5):
                initial_state = None
                goal_state = None
                self.terminated = True
        reward = 0
        
        state = self.getState()

        
        return ((state, reward, self.terminated, self.terminated))

    def checkCollision(self, state, margin = 0.2):
        # Check if our rover collides with any of the obstacles
        obstacles = self.maze.get_obstacles()
        collisions = np.linalg.norm(state[:2] - obstacles[:,:2], axis = 1) < obstacles[:,2] + margin
        return np.sum(collisions)
    
    def isGoal(self, state, margin = 0.2):
        return np.linalg.norm(state[:2] - self.goal_state) < margin
    
    def push2AugmentedState(self, new_state):
        self.augmentedState[:self.N-1, :] = self.augmentedState[1:,:]
        self.augmentedState[self.N-1, :len(new_state)] = new_state
        
    
    def step(self, action, T = 5, remember = False):
        """
        Parameters
        ----------
        action : int
        Enumerations are
            0 --> stop
            1 --> forward
            2 --> left
            3 --> back
            4 --> right
            5 --> forward + right
            6 --> forward + left
            7 --> backward + left
            8 --> backward + right
            9 --> CCW 90 degrees
            10 --> CW 90 degrees
        
        step_side: meters to move in each action
        Returns
        -------
            None.
            
        Remember: boolean to remember the robot path or not 
        """
        
        max_dist = self.size * 2 * np.sqrt(2)
        reward = 0
        
        old_state = self.rover.state.copy()
        next_state = self.rover.state.copy()
        
        dt = 1/T

  
        for n in range(T):
            if n < 1:
                next_state = self.rover.step(action, dt)
            else:
                next_state = self.rover.step(0, dt)
            self.maze.moveObstacles(dt)
            
            if remember:
                self.rover.past_states = np.vstack((self.rover.past_states, next_state))                
                            
            if  self.checkCollision(next_state):
                self.terminated = True
                reward = self.collision_reward
                break
            
            if self.isGoal(next_state):
                self.terminated = True
                reward = self.goal_reward
                break
            
            # wrap the angle in between -pi to pi
            next_state[2] = self.wrapAngle(next_state[2])
            self.rover.state = next_state # Set next state to current state
            
            
        self.current_step += 1
        
        #reward for closing in for the goal
        old_dist = np.linalg.norm(old_state[:2] - self.goal_state)
        dist = np.linalg.norm(next_state[:2] - self.goal_state)
        reward += (old_dist - dist) * 5
        
        # game over, you've gone too far
        if dist >= max_dist:
            reward = self.max_dist_reward
            self.terminated = True
        
        """
        # reward for getting your line of sight straigth to goal
        old_line_of_sight = self.goal_state - old_state[:2]
        old_angle = np.arctan2(old_line_of_sight[1], old_line_of_sight[0]) - old_state[2]         
        line_of_sight = self.goal_state - self.rover.state[:2]
        angle = np.arctan2(line_of_sight[1], line_of_sight[0]) - self.rover.state[2] 
        reward += (np.abs(old_angle) - np.abs(angle)) * 2.5 # positive reward for facing towards the goal
        """
        
        # penalize being too close to an obstacle
        if self.numObstacles:
            obstacles = self.maze.getObstacleStates()
            relative_obs = obstacles[:,:2] - self.rover.state[:2]
            relative_obs = np.min(np.linalg.norm(relative_obs, axis = 1) - obstacles[:,2])
            
            
            if relative_obs < self.close_distance_penalty_threshold:
                reward -= 1/(1 + relative_obs)
           
        # penalize time (Gym's CarRacing does it with -0.1 for each frame), we do it 
        # for each step taken
        reward -= 0.5
        
        state = self.getState()

    
        
        return (state, reward, self.terminated, self.terminated)
    
    
    def wrapAngle(self, angle):
        return (angle+np.pi)%(2*np.pi)-np.pi
    
    
    def pushStateToMemory(self, state):
        if len(state) < 5:
            self.past_states.append(state)
        
        if len(state) == 5:
            self.pastStates[:4] = self.past_states[1:]
            self.pastStates[4] = state
            
    
    def render(self):
        fig, ax = plt.subplots()
        fig.dpi = 300
        ax.set_xlim((-self.size_x * 1.5, self.size_x * 1.5))
        ax.set_ylim((-self.size_y * 1.5, self.size_y * 1.5))
        ax.axis('equal')
        plt.xlim(((-self.size_x * 1.5, self.size_x * 1.5)))
        plt.ylim((-self.size_y * 1.5, self.size_y * 1.5))
        
        
        
        for i in range(self.numObstacles):
            circle = plt.Circle(self.maze.obstacles[i][:2], self.maze.obstacles[i][2], color='k')
            ax.add_patch(circle)
        
        circle = plt.Circle(self.rover.state[:2], self.observable_distance, color='k', fill = False) 
        ax.add_patch(circle)

        circle = plt.Circle(self.rover.state[:2], self.close_distance_penalty_threshold, color='r', alpha = 0.2) 
        ax.add_patch(circle)
        
        #ax.scatter(self.goal_state[0], self.goal_state[1], c = "g")
        circle = plt.Circle(self.goal_state, 0.1, color='g')
        ax.add_patch(circle)

        circle = plt.Circle(self.rover.state[:2], 0.1, color='y')
        ax.add_patch(circle)

        
        traj = self.rover.past_states

        ax.plot(traj[:,0], traj[:,1], "y--")
        
        ax.set_xlabel("x (meters)")
        ax.set_ylabel("y (meters)")
        
        lidar_obs = self.rayCast()

        plt.scatter(lidar_obs[:,2], lidar_obs[:,3]) # x and y 
        
        plt.show()
    
    def getOccupancyGrid(self, discretization = 3): #discretization: how well you sample 1 m^2 grid. (ie 2 means 2x2 grid in 1m^2) 
        size = self.size
        grid = np.zeros((2*int(size)*discretization, 2*int(size)*discretization))

        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                point = np.asarray([j/discretization - size, -i/discretization + size])
                
                empty = True
                for obstacle_idx in range(self.numObstacles):
                    if np.linalg.norm(self.maze.obstacles[obstacle_idx,:2] - point) < self.maze.obstacles[obstacle_idx, 2]:
                        empty = False
                    
                if not empty:
                    grid[i,j] = 1
        
        j_pos = (self.rover.state[0] + size)*discretization
        i_pos = (-self.rover.state[1] + size) *discretization
        rover_state = np.asarray([int(i_pos), int(j_pos)])
        
        j_pos = (self.goal_state[0] + size)*discretization
        i_pos = (-self.goal_state[1] + size) *discretization
        goal_state = np.asarray([int(i_pos), int(j_pos)])
        return rover_state, goal_state, grid, discretization, size

    def rayCast(self):
        angles = np.linspace(0, 2*np.pi, self.lidar_resolution)
        obstacles = self.maze.get_obstacles().copy()
        rover_pos = self.rover.state[:2]
        rover_ground_angle = self.rover.state[2]
        
        dist = np.linalg.norm(obstacles[:,:2] - rover_pos, axis = 1)
        indices = np.argsort(dist)
        sorted_obstacles = obstacles[indices]
        
        pos = np.concatenate([self.shootSingleRay(sorted_obstacles, angle, rover_pos, rover_ground_angle) for angle in angles])
        pos = pos.reshape(-1, 3)

        pos = np.hstack((angles.reshape(-1, 1), pos))
        return pos

    def shootSingleRay(self, obstacles, angle, rover_pos, rover_ground_angle):
        rover_angle = rover_ground_angle + angle  # Adjust the angle
        
        # Direction vector for the ray
        ray_direction = np.array([np.cos(rover_angle), np.sin(rover_angle)])
    
        
        # For each obstacle, check for collision
        for obstacle in obstacles:
            obs_pos = np.array(obstacle[:2])  # [posx, posy] of the obstacle
            obs_radius = obstacle[2]  # radius of the obstacle
            
            # Vector from the rover to the center of the obstacle
            to_obstacle = obs_pos - rover_pos
            
            # Project the vector onto the ray direction
            proj_length = np.dot(to_obstacle, ray_direction)
            if proj_length < 0: # ray is directed to +180 direction 
                continue
            proj_point = rover_pos + proj_length * ray_direction # w.r.t. global
            
            # Distance from the projected point to the center of the obstacle
            dist_to_center = np.linalg.norm(obs_pos - proj_point)
            
            # Check if the distance is less than or equal to the radius (collision)
            if dist_to_center <= obs_radius:
                # Find collision point
                offset = np.sqrt(obs_radius**2 - dist_to_center**2)
                los = (to_obstacle)/np.linalg.norm(to_obstacle) 
                collision_point = proj_point - offset * los
                
                obs_dist = np.linalg.norm(collision_point - rover_pos)
                if obs_dist < self.observable_distance:
                    dist = np.linalg.norm(collision_point - rover_pos)
                    return dist, collision_point[0], collision_point[1]  # Return the first collision point
        
        collision_point = rover_pos + self.observable_distance * ray_direction # No collision
        return self.observable_distance, collision_point[0], collision_point[1]
        
        
    def plotTrajectories(self):
        if not self.maze.save_traj:
            return
        if self.numObstacles == 0:
            return

        obstacle_trajectories = self.maze.traj         
        
        fig, ax = plt.subplots()
        fig.dpi = 300
        ax.axis('equal')
        traj = self.rover.past_states
        
        plt.scatter(self.goal_state[0], self.goal_state[1], color = "g")
        plt.plot(traj[:,0], traj[:,1], "y", label = "Robot")
        

        for i in range(self.numObstacles):
            #plt.scatter(obstacle_trajectories[i, 0, 0], obstacle_trajectories[i, 1, 0], color = "k")
            plt.plot(obstacle_trajectories[i, 0, :], obstacle_trajectories[i, 1, :], "k")

            circle = plt.Circle(obstacle_trajectories[i, :, -1], self.maze.obstacles[i, 2], color='k', fill = True) 
            ax.add_patch(circle)    
    
            circle = plt.Circle(obstacle_trajectories[i, :, 0], self.maze.obstacles[i, 2], color='k', fill = True, alpha = 0.1) 
            ax.add_patch(circle)  


        len_traj = self.rover.past_states.shape[0]
        for j in range(0,len_traj, 5):
            circle = plt.Circle(self.rover.past_states[j, :2], 0.15, color='y', fill = True, alpha = j/len_traj) 
            ax.add_patch(circle)             
        
        len_traj = obstacle_trajectories.shape[2]
        for i in range(self.numObstacles):
            for j in range(0,len_traj, 5):
                circle = plt.Circle(obstacle_trajectories[i, :, j], self.maze.obstacles[i, 2], color='k', fill = True, alpha = j/len_traj) 
                ax.add_patch(circle)   
                
        

        plt.title('Obstacle Trajectories Over Time')
        plt.xlabel('X position')
        plt.ylabel('Y position')
        plt.legend(loc='best', bbox_to_anchor=(1.05, 1), borderaxespad=0.)  
        plt.show()
    
def playGame(agent,
             device,
             epsilon = 0,
             initial_state = None,
             goal_state = None,
             size_x = 2,
             size_y = 1.5,
             numObstacles = 5,
             max_step = 50,
             lidar_resolution = 45,
             assign_velocities = True,
             assign_accelerations = False,
             maxStep = 500,
             render = True,
             observation_noise = True,
             action_noise = True,
             print_score = False,
             env = None,
             observation = None,
             show_Traj = True):
    
    if env is None:
        env = environment()
        observation = env.reset(initial_state = initial_state,
                                goal_state = goal_state,
                                size_x = size_x,
                                size_y = size_y,
                                numObstacles = numObstacles,
                                max_step = max_step,
                                assign_velocities = assign_velocities,
                                assign_accelerations = assign_accelerations,
                                noisy_observations = observation_noise,
                                action_noise = action_noise,
                                lidar_resolution = lidar_resolution)[0]
    else:
        observation = observation
    
    env.maze.save_traj = True
        
    terminal = False
    success = 0
    score = 0
    
    decision_times = np.asarray([])
    
    t = 0
    while (not terminal) and t < maxStep:    
        #print(observation[:2])
        
        t_init = time.perf_counter() 
        action = agent.getAction(observation, epsilon, device)    
        t_final = time.perf_counter() 
        decision_times = np.append(decision_times, t_final - t_init)

        """
        #preset actions for test
        action = 0
        if t < 3:
            action = 1
        elif t < 7:
            action = 2
        elif t < 8:
            action = 9
        elif t < 12:
            action = 1
        """    

        step = env.step(action, remember = True)
        observation = step[0]
        reward = step[1]
        terminal = step[2]

        score += reward

        
        if t % 1 == 0 and render:
            env.render()
    
        if reward > 80 and terminal: # if reward is big, and this is a terminal node, robot achieved goal
            success = 1
        
        if reward < -80 and terminal:
            success = -1
        
        t += 1
    
    if print_score:
        print("Final Score is: ", score)
    
    if show_Traj:
        env.plotTrajectories()
    
    traj = env.rover.past_states[:,:2]
    return score, success, np.mean(decision_times), traj
      