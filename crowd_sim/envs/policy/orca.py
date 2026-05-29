from __future__ import division
import numpy as np
import rvo2
from crowd_sim.envs.policy.policy import Policy
from crowd_sim.envs.utils.action import ActionXY
import logging

class ORCA(Policy):
    def __init__(self):
        """
        Policy class for ORCA (Optimal Reciprocal Collision Avoidance).
        """
        super(ORCA, self).__init__()
        self.name = 'ORCA'
        self.trainable = False
        self.multiagent_training = None
        self.kinematics = 'holonomic'
        self.safety_space = 0
        self.neighbor_dist = 10
        self.max_neighbors = 10
        self.time_horizon = 1
        self.time_horizon_obst = 1
        self.radius = 0.3 # Ajustado a un radio más estándar, puedes cambiarlo si necesitas
        self.max_speed = 1 # Velocidad máxima ajustada
        self.sim = None
        
        # Lista para recibir los vértices de los obstáculos desde CrowdSim
        self.obstacles = [] 

    def configure(self, config):
        return

    def set_phase(self, phase):
        return

    def predict(self, state):
        """
        Create a rvo2 simulation at each time step and run one step.
        """
        self_state = state.self_state
        params = self.neighbor_dist, self.max_neighbors, self.time_horizon, self.time_horizon_obst
        
        # Si cambia el número de agentes, reiniciamos el simulador
        if self.sim is not None and self.sim.getNumAgents() != len(state.human_states) + 1:
            del self.sim
            self.sim = None
            
        if self.sim is None:
            self.sim = rvo2.PyRVOSimulator(self.time_step, *params, self.radius, self.max_speed)
            
            # --- NUEVA LÓGICA: CARGAR OBSTÁCULOS DINÁMICAMENTE ---
            # Si se han pasado obstáculos desde el entorno, los agregamos aquí.
            if self.obstacles:
                for obstacle_vertices in self.obstacles:
                    self.sim.addObstacle(obstacle_vertices)
                
                # CRUCIAL: Procesar los obstáculos para construir el mapa de navegación
                self.sim.processObstacles()
            # -----------------------------------------------------

            # Agregar al propio agente (índice 0)
            self.sim.addAgent(self_state.position, *params, self_state.radius + 0.01 + self.safety_space,
                              self_state.v_pref, self_state.velocity)
            
            # Agregar a los vecinos (otros humanos/robot)
            for human_state in state.human_states:
                self.sim.addAgent(human_state.position, *params, human_state.radius + 0.01 + self.safety_space,
                                  self.max_speed, human_state.velocity)
        else:
            # Si el simulador ya existe, solo actualizamos posiciones y velocidades
            self.sim.setAgentPosition(0, self_state.position)
            self.sim.setAgentVelocity(0, self_state.velocity)
            for i, human_state in enumerate(state.human_states):
                self.sim.setAgentPosition(i + 1, human_state.position)
                self.sim.setAgentVelocity(i + 1, human_state.velocity)

        # Calcular la velocidad preferida (hacia la meta)
        velocity = np.array((self_state.gx - self_state.px, self_state.gy - self_state.py))
        speed = np.linalg.norm(velocity)
        
        # Usamos la velocidad preferida del estado o limitamos a max_speed
        human_vmax = self_state.v_pref if self_state.v_pref is not None else self.max_speed
        
        if speed > 0:
            pref_vel = human_vmax * (velocity / speed)
        else:
            pref_vel = np.array([0,0])

        # Establecer la velocidad deseada para el agente principal
        self.sim.setAgentPrefVelocity(0, tuple(pref_vel))
        
        # Para los otros agentes, asumimos velocidad 0 (o idealmente deberíamos estimar su meta)
        # RVO2 funciona mejor asumiendo velocidad 0 para vecinos si no se conoce su intención.
        for i, human_state in enumerate(state.human_states):
            self.sim.setAgentPrefVelocity(i + 1, (0, 0))

        # Ejecutar un paso de simulación para obtener la velocidad segura (evasión)
        self.sim.doStep()
        
        # Devolver la nueva velocidad como acción
        action = ActionXY(*self.sim.getAgentVelocity(0))
        self.last_state = state

        return action