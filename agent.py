import numpy as np
class Agent():
    def __init__(self, initial_state):
        """
        Parameters
        ----------
        initial_state : numpy array of size 3
            [x_pos, y_pos, facing_direction, 
             x_vel, y_vel, rotation, 
             x_acc, y_acc, rot_acc]
            
            facing_direction: angle in radians
            
            
        Returns
        -------
        None.

        """
        
        
        self.state = np.concatenate((initial_state, np.zeros(6)))
        self.past_states = self.state
        
        self.a1 = 0.044
        self.a2 = 11.5708
        self.a3 = 2.4558
        self.a4 = 2.4545
        self.a5 = 3.001
        self.a6 = 3.001
        self.a7 = 3.001
        self.a8 = 0.0622
        
        self.r = 0.04
        
        self.J = (1/self.r) * np.asarray([[1, -1, -1 * 0.3],
                                     [1, 1, -1 * 0.3],
                                     [1, -1, 1 * 0.3]])
    
    
    def getM(self):
        beta = self.state[2]
        alpha = np.pi/4
        
        M = np.zeros((3,3))
        
        M[0, 0] = self.a1 * np.sin(beta) + self.a2 * np.cos(beta - alpha)
        M[0, 1] = self.a2 * np.sin(beta - alpha) - self.a1 * np.cos(beta)
        M[0, 2] = -self.a3
        
        M[1, 0] = self.a2 * np.cos(beta + alpha) - self.a8 * np.sin(beta - alpha)
        M[1, 1] = self.a8 * np.cos(beta - alpha) + self.a2 * np.sin(beta + alpha)
        M[1, 2] = -self.a4
        
        M[2, 0] = self.a1 * np.cos(beta) + self.a2 * np.cos(beta - alpha)
        M[2, 1] = self.a2 * np.sin(beta - alpha) + self.a1 * np.sin(beta)
        M[2, 2] = self.a3
        
        return M    
    
    def getR(self):
        beta = self.state[2]
        R = np.eye(3)
        
        R[0,0] = np.asarray(np.cos(beta)) 
        R[0,1] = np.asarray(-np.sin(beta))
        R[1,0] = np.asarray(np.sin(beta))
        R[1,1] = np.asarray(np.cos(beta))
        
        return R
    
    def getC(self):
        C =  np.zeros((3, 3))
        
        beta = self.state[2]
        alpha = np.pi/4
        beta_dot = self.state[5]        
        
        
        C[0, 0] = -self.a2 * np.sin(beta - alpha) * beta_dot
        C[0, 1] = self.a2 * np.cos(beta - alpha) * beta_dot
        
        C[1,0] = -self.a2 * np.sin(beta + alpha) * beta_dot
        C[1, 1] = self.a2 * np.cos(beta + alpha) * beta_dot

        C[2,0] = -self.a2 * np.sin(beta - alpha) * beta_dot
        C[2, 1] = self.a2 * np.cos(beta - alpha) * beta_dot
        
        return C
    
    def discrete_action2actuation(self, action):
        actuation = np.zeros(3)
        if action == 0:
            actuation = np.zeros(3)
        elif action == 1:
            actuation = np.asarray([1, 1, 1]) * 10
        elif action == 2:
            actuation = np.asarray([-1, 1, -1]) * 10
        elif action == 3:
            actuation = np.asarray([-1, -1, -1]) * 10
        elif action == 4:
            actuation = np.asarray([1, -1, 1]) * 10
        elif action == 5:
            actuation = np.asarray([1, 0, 1]) * 10
        elif action == 6:
            actuation = np.asarray([0, 1, 0]) * 10
        elif action == 7:
            actuation = np.asarray([-1, 0, -1]) * 10
        elif action == 8:
            actuation = np.asarray([0, -1, 0]) * 10
        elif action == 9:
            actuation = np.asarray([-1, -1, 1]) * 10
        elif action == 10:
            actuation = np.asarray([1, 1, -1]) * 10
        
        return actuation
    
        
    
    def step(self, action, dt):
        
        actuation = self.discrete_action2actuation(action)
        
        M = self.getM()
        C = self.getC()
        
        R = self.getR()
        
        J = self.J
        
        v = self.state[0:3]
        v_dot = self.state[3:6]

        omega = J @ R.T @ v_dot 
        F =  np.asarray([self.a5, self.a6, self.a7]) * np.sign(omega)
        actuation = actuation.reshape(-1)
        
        """
        print(action)
        print(F)
        print(v_dot)
        print(C @ v_dot)
        print(self.state[5])
        print(C)
        print()
        print(M)
        print()
        print(np.linalg.inv(M))
        """

        #calculate dynamics (Maggi's equation) (Zenon Hendzel)
        v_dot_dot = np.linalg.inv(M) @ (actuation.reshape(3) - F - C @ v_dot)
        #print(v_dot_dot)


        
        # update wheel velocities
        v_dot_new = v_dot +  v_dot_dot * dt
        
        # there shouldn't be any sign change in velocities due to friction
        for i in range(3):
            if v_dot_new[i] * v_dot[i] < 0:
                v_dot_new[i] = 0
        
        
        v_new = v + v_dot_new * dt
        

            
        
        # insert it back to state
        next_state = np.concatenate((v_new, v_dot_new, v_dot_dot))
        
        
        return next_state
        
        
        
    

