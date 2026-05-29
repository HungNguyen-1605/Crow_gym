# Author: Changan Chen <changanvr@gmail.com>
# Modified by: Keyu Li <kyli@link.cuhk.edu.hk>

from __future__ import absolute_import
import logging
import gym
import matplotlib.lines as mlines
import numpy as np
import rvo2
import torch
from matplotlib import patches
from matplotlib.patches import Rectangle, Polygon
from numpy.linalg import norm
import re

# import sys
# files_path = '/home/rise2/Gabriel/CrowdNav'
# if files_path not in sys.path:
#     sys.path.insert(0, files_path)
    
#print(sys.path)

from crowd_sim.envs.utils.human import Human
from crowd_sim.envs.utils.info import *
from crowd_sim.envs.utils.utils import *
from crowd_sim.envs.utils.Astar import *
import random
import math
import sympy as sp

class CrowdSim(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self):
        """
        Movement simulation for n+1 agents
        Agent can either be human or robot.
        humans are controlled by a unknown and fixed policy.
        robot is controlled by a known and learnable policy.

        """
        self.time_limit = None
        self.time_step = None
        self.robot = None
        self.robot_path_length = 0  # @lky
        self.humans = None
        self.global_time = None
        self.human_times = None
        # reward function
        self.success_reward = None
        self.collision_penalty = None
        self.discomfort_dist = None
        self.discomfort_penalty_factor = None
        self.heading_reward = None
        self.maintaining_reward = None
        self.standard_variation = None
        self.collision_wall_penalty = None
        self.R_safe = None
        self.R_min = None
        # simulation configuration
        self.config = None
        self.case_capacity = None
        self.case_size = None
        self.case_counter = None
        self.randomize_attributes = None
        self.train_val_sim = None
        self.test_sim = None
        self.square_width = None
        self.circle_radius = None
        self.human_num = None
        # for visualization
        self.states = None
        self.action_values = None
        self.attention_weights = None
        # for block_area
        self.block_area1 = None
        self.block_area2 = None
        self.block_area3 = None
        # Shortest path
        self.short_path = None
        
        #block area for round road
        '''self.outer_circle = None
        self.lane_y_coord = None
        self.lane_x1_coord = None
        self.lane_x2_coord = None
        self.num_elements = None

        self.angles = None #np.linspace(np.arctan(lane_y_coord/lane_x1_coord), np.pi - np.arctan(lane_y_coord/lane_x1_coord), num_elements)
        self.outer_circle_radius = None #np.sqrt(np.power(lane_x1_coord, 2) + np.power(lane_y_coord, 2))
        self.inner_circle_radius = None
        self.circle_center = None'''

        #Block area por S path
        self.small_radius = None
        self.big_radius = None
        self.lower_center = None
        self.upper_center = None
        self.lower_circle_angles = None
        self.upper_circle_angles = None
        
        self.number_static_humans = None

        #Position where the robot starts and ends
        self.initial_robot_px = None
        self.initial_robot_py = None
        self.robot_gx = None
        self.robot_gy = None
        
        #Lists for the plot
        self.gif_w_points = None
        self.dist_orient_wp = None
        self.rob_wp_vectors = None
        self.xs = None
        self.ys = None
        self.curr_wp = None

        # DEFINIR VÉRTICES DE OBSTÁCULOS PARA ORCA (Sentido Antihorario)
        self.obstacles_vertices = []

        # --- NUEVOS OBSTÁCULOS CENTRALES EN FORMA DE "L" ---
        
        # 1. Primera L (Izquierda/Abajo)
        # Coordenadas: (-10, -10), (0, -10), (0, -5), (-5, -5), (-5, 10), (-10, 10)
        self.obstacles_vertices.append([
            (-10, -10), (0, -10), (0, -5), (-5, -5), (-5, 10), (-10, 10)
        ])

        # 2. Segunda L (Derecha/Arriba)
        # Coordenadas: (5, -10), (10, -10), (10, 10), (0, 10), (0, 5), (5, 5)
        self.obstacles_vertices.append([
            (5, -10), (10, -10), (10, 10), (0, 10), (0, 5), (5, 5)
        ])

        # --- OBSTÁCULOS DE LOS BORDES (SE MANTIENEN IGUAL) ---
        
        # 3. ARRIBA (Pegado a y=20)
        self.obstacles_vertices.append([(-7, 17.5), (7, 17.5), (7, 20), (-7, 20)])

        # 4. ABAJO (Pegado a y=-20)
        self.obstacles_vertices.append([(7, -20), (-7, -20), (-7, -17.5), (7, -17.5)])

        # 5. DERECHA (Pegado a x=20)
        self.obstacles_vertices.append([(17.5, -7), (20, -7), (20, 7), (17.5, 7)])

        # 6. IZQUIERDA (Pegado a x=-20)
        self.obstacles_vertices.append([(-20, -7), (-17.5, -7), (-17.5, 7), (-20, 7)])

    def set_human_num(self, human_num):
        self.human_num = human_num

    def set_humans(self, humans):
        self.humans = humans


    def configure(self, config):
        self.config = config
        self.time_limit = config.getint('env', 'time_limit')
        self.time_step = config.getfloat('env', 'time_step')
        self.randomize_attributes = config.getboolean('env', 'randomize_attributes')
        self.success_reward = config.getfloat('reward', 'success_reward')
        self.collision_penalty = config.getfloat('reward', 'collision_penalty')
        self.discomfort_dist = config.getfloat('reward', 'discomfort_dist')
        self.discomfort_penalty_factor = config.getfloat('reward', 'discomfort_penalty_factor')
        self.heading_reward = config.getfloat('reward', 'heading_reward')
        self.maintaining_reward = config.getfloat('reward', 'maintaining_reward')
        self.standard_variation = config.getfloat('reward', 'standard_variation')
        self.collision_wall_penalty = config.getfloat('reward', 'collision_wall_penalty')
        self.R_safe = config.getfloat('reward', 'R_safe')
        self.R_min = config.getfloat('reward', 'R_min')
        # Please input four points to make block area
        # Please input the center points, radius1, radius2
        self.block_area1 = [[-2,5],[-6,5],[-6,2],[-2,2]]
        self.block_area2 = [[6.5,-6],[2.5,-6],[2.5,-9],[6.5,-9]]
        self.block_area3 = [[8,-8],10,15]    

        # Short path
        s_start = (15, -15)
        s_goal = (-15, 15)

        astar = AStar(s_start, s_goal, "euclidean")
        self.short_path, visited = astar.searching()
        #Block area for a round road
        '''self.outer_circle = []
        self.lane_y_coord = 3.5
        self.lane_x1_coord = 9.5
        self.lane_x2_coord = 22
        self.num_elements = 30

        self.angles = np.linspace(np.arctan(self.lane_y_coord/self.lane_x1_coord), np.pi - np.arctan(self.lane_y_coord/self.lane_x1_coord), self.num_elements)
        self.outer_circle_radius = np.sqrt(np.power(self.lane_x1_coord, 2) + np.power(self.lane_y_coord, 2))
        self.inner_circle_radius = 5
        self.circle_center = (0,0)'''
        
        #Block area for S path
        self.small_radius = 7.0
        self.big_radius = 13.6
        self.lower_center = (0,0)
        self.upper_center = (0, self.big_radius + self.small_radius)
        self.lower_circle_angles = ((1.0/2)*np.pi, (3.0/2)*np.pi)
        #self.angles_lower_circle = np.linspace((1.0/2)*np.pi, (3.0/2)*np.pi)

        #self.lower_small_circle =[]
        #self.lower_big_circle = []
        #self.upper_small_circle = []
        #self.upper_big_circle = []

        #self.min_x = 0.0
        #temp = 0.0

        #for i in range(len(self.angles_lower_circle) - 1):
        #    x1 = self.small_circle_radius*np.cos(self.angles_lower_circle[i])
        #    y1 = self.small_circle_radius*np.sin(self.angles_lower_circle[i])
        #    x2 = self.small_circle_radius*np.cos(self.angles_lower_circle[i+1])
        #    y2 = self.small_circle_radius*np.sin(self.angles_lower_circle[i+1])
        #    self.lower_small_circle.append([[x1,y1],[x2,y2]])

        #    x3 = self.big_circle_radius*np.cos(self.angles_lower_circle[i])
        #    y3 = self.big_circle_radius*np.sin(self.angles_lower_circle[i])
        #    x4 = self.big_circle_radius*np.cos(self.angles_lower_circle[i+1])
        #    y4 = self.big_circle_radius*np.sin(self.angles_lower_circle[i+1])
        #    self.lower_big_circle.append([[x3,y3],[x4,y4]])

        #    temp = min([x1, x2, x3, x4])
        #    self.min_x = min([temp, self.min_x])
            #print('self.min_x', self.min_x)

        #self.upper_circle_center = (0 + self.lower_big_circle[0][0][0], self.small_circle_radius + self.big_circle_radius)
        #self.angles_upper_circle = np.linspace(-(1.0/2)*np.pi, (1.0/2)*np.pi)
        self.upper_circle_angles = (-(1.0/2)*np.pi, (1.0/2)*np.pi)
        #self.max_x = 0.0
        #temp = 0.0

        #for i in range(len(self.angles_upper_circle) - 1):
        #    x5 = self.small_circle_radius*np.cos(self.angles_upper_circle[i]) + self.upper_circle_center[0]
        #    y5 = self.small_circle_radius*np.sin(self.angles_upper_circle[i]) + self.upper_circle_center[1]
        #    x6 = self.small_circle_radius*np.cos(self.angles_upper_circle[i+1]) + self.upper_circle_center[0]
        #    y6 = self.small_circle_radius*np.sin(self.angles_upper_circle[i+1]) + self.upper_circle_center[1]
        #    self.upper_small_circle.append([[x5,y5],[x6,y6]])

        #    x7 = self.big_circle_radius*np.cos(self.angles_upper_circle[i]) + self.upper_circle_center[0]
        #    y7 = self.big_circle_radius*np.sin(self.angles_upper_circle[i]) + self.upper_circle_center[1]
        #    x8 = self.big_circle_radius*np.cos(self.angles_upper_circle[i+1]) + self.upper_circle_center[0]
        #    y8 = self.big_circle_radius*np.sin(self.angles_upper_circle[i+1]) + self.upper_circle_center[1]
        #    self.upper_big_circle.append([[x7,y7],[x8,y8]])

        #    temp = max([x5, x6, x7, x8])
            #print('self.max_x', self.max_x)
        #    self.max_x = max(self.max_x, temp)
            #print('self.max_x', self.max_x)

        #print('max_x: ', self.max_x)

        self.number_static_humans = 2

        #Robot goal and initial position
        #self.initial_robot_px = random.uniform(self.lower_center[0] + self.robot.radius, self.big_radius - robot.radius) 
        #self.initial_robot_py = random.uniform(-self.big_radius, -self.small_radius)#self.lower_small_circle[-1][1][1] - self.small_circle_radius/2.0
        #self.final_robot_gx = -self.big_radius + 1
        #self.final_robot_gy = random.uniform(-self.big_radius, 2*self.big_radius - self.small_radius)#self.upper_small_circle[-1][1][1] + self.small_circle_radius/2.0
        
        if self.config.get('humans', 'policy') == 'orca':
            self.case_capacity = {'train': np.iinfo(np.uint32).max - 2000, 'val': 1000, 'test': 1000}
            self.case_size = {'train': np.iinfo(np.uint32).max - 2000, 'val': config.getint('env', 'val_size'),
                              'test': config.getint('env', 'test_size')}
            self.train_val_sim = config.get('sim', 'train_val_sim')
            self.test_sim = config.get('sim', 'test_sim')
            self.square_width = config.getfloat('sim', 'square_width')
            self.circle_radius = config.getfloat('sim', 'circle_radius')
            self.human_num = config.getint('sim', 'human_num')
        else:
            raise NotImplementedError
        self.case_counter = {'train': 0, 'test': 0, 'val': 0}

        logging.info('human number: {}'.format(self.human_num))
        if self.randomize_attributes:
            logging.info("Randomize human's radius and preferred speed")
        else:
            logging.info("Not randomize human's radius and preferred speed")
        logging.info('Training simulation: {}, test simulation: {}'.format(self.train_val_sim, self.test_sim))
        logging.info('Square width: {}, circle width: {}'.format(self.square_width, self.circle_radius))

    def set_robot(self, robot):
        self.robot = robot

    '''def generate_random_human_position(self, human_num, rule):
        """
        Generate human position according to certain rule
        Rule square_crossing: generate start/goal position at two sides of y-axis
        Rule circle_crossing: generate start position on a circle, goal position is at the opposite side

        :param human_num:
        :param rule:
        :return:
        """
        # initial min separation distance to avoid danger penalty at beginning
        if rule == 'square_crossing':
            self.humans = []
            for i in range(human_num):
                self.humans.append(self.generate_square_crossing_human())
        elif rule == 'circle_crossing':
            self.humans = []
            for i in range(human_num):
                self.humans.append(self.generate_circle_crossing_human())
        elif rule == 'static':
            self.humans = []
            for i in range(human_num):
                self.humans.append(self.generate_static_human())
        elif rule == 'no':
            self.humans = []
            for i in range(human_num):
                self.humans.append(self.generate_fake_human())
        elif rule == 'circle_static':
            self.humans = []
            for i in range(human_num):
                if i < 2:
                    self.humans.append(self.generate_static_human())
                else:
                    self.humans.append(self.generate_circle_crossing_human())
        elif rule == 'square_static':
            self.humans = []
            for i in range(human_num):
                if i < 2:
                    self.humans.append(self.generate_static_human())
                else:
                    self.humans.append(self.generate_square_crossing_human())
        elif rule == 'mixed':
            # mix different raining simulation with certain distribution
            static_human_num = {0: 0.05, 1: 0.2, 2: 0.2, 3: 0.3, 4: 0.1, 5: 0.15}
            dynamic_human_num = {1: 0.3, 2: 0.3, 3: 0.2, 4: 0.1, 5: 0.1}
            static = True if np.random.random() < 0.2 else False
            prob = np.random.random()
            for key, value in sorted(static_human_num.items() if static else dynamic_human_num.items()):
                if prob - value <= 0:
                    human_num = key
                    break
                else:
                    prob -= value
            self.humans = []
            if static:
                print("mode: static")
                # randomly initialize static objects in a square of (width, height)
                width = 4
                height = 8
                if human_num == 0:
                    print("human num: 0, set fake human:(0, -10, 0, -10, 0, 0, 0)")
                    human = Human(self.config, 'humans')
                    human.set(0, -10, 0, -10, 0, 0, 0)
                    self.humans.append(human)
                for i in range(human_num):
                    human = Human(self.config, 'humans')
                    if np.random.random() > 0.5:
                        sign = -1
                    else:
                        sign = 1
                    while True:
                        px = np.random.random() * width * 0.5 * sign
                        py = (np.random.random() - 0.5) * height
                        collide = False
                        for agent in [self.robot] + self.humans:
                            if norm((px - agent.px, py - agent.py)) < human.radius + agent.radius + self.discomfort_dist:
                                collide = True
                                break
                        if not collide:
                            break
                    human.set(px, py, px, py, 0, 0, 0)
                    self.humans.append(human)
            else:
                # the first 2 two humans will be in the circle crossing scenarios
                # the rest humans will have a random starting and end position
                print("mode: dynamic")
                for i in range(human_num):
                    if i < 2:
                        human = self.generate_circle_crossing_human()
                    else:
                        human = self.generate_square_crossing_human()
                    self.humans.append(human)
            self.human_num = len(self.humans)
            self.human_times = [0] * self.human_num
            print("human number:", self.human_num)
        else:
            raise ValueError("Rule doesn't exist")'''

    def check_collision_with_walls(self, px, py, radius):
        """
        Verifica si una posición (px, py) choca con alguno de los obstáculos (L1, L2 o Bordes).
        """
        # Margen de seguridad para que no nazcan pegados a la pared
        r = radius + 0.2 
        
        # --- 1. L1 (Izquierda) ---
        # Parte Vertical: x[-10, -5], y[-10, 10]
        if (-10-r < px < -5+r) and (-10-r < py < 10+r): return True
        # Parte Horizontal Baja: x[-5, 0], y[-10, -5]
        if (-5-r < px < 0+r) and (-10-r < py < -5+r): return True
        
        # --- 2. L2 (Derecha) ---
        # Parte Vertical: x[5, 10], y[-10, 10]
        if (5-r < px < 10+r) and (-10-r < py < 10+r): return True
        # Parte Horizontal Alta: x[0, 5], y[5, 10]
        if (0-r < px < 5+r) and (5-r < py < 10+r): return True

        # --- 3. BORDES ORIGINALES ---
        # Arriba: y[17.5, 20], x[-7, 7]
        if (-7-r < px < 7+r) and (17.5-r < py < 20+r): return True
        # Abajo: y[-20, -17.5], x[-7, 7]
        if (-7-r < px < 7+r) and (-20-r < py < -17.5+r): return True
        # Derecha: x[17.5, 20], y[-7, 7]
        if (17.5-r < px < 20+r) and (-7-r < py < 7+r): return True
        # Izquierda: x[-20, -17.5], y[-7, 7]
        if (-20-r < px < -17.5+r) and (-7-r < py < 7+r): return True
        
        return False # Posición segura
    
    def generate_random_human_position(self, human_num, rule):
        logging.info("human number: " + str(human_num))
        """
        Generate human position according to certain rule
        Rule square_crossing: generate start/goal position at two sides of y-axis
        Rule circle_crossing: generate start position on a circle, goal position is at the opposite side
        """
        self.humans = []
        
        # Caso 1: Sin humanos (Dummy/Fake)
        if rule == 'no':
            for i in range(human_num):
                self.humans.append(self.generate_fake_human())
        
        # Caso 2: Solo humanos estáticos
        elif rule == 'static':
            for i in range(human_num):
                self.humans.append(self.generate_static_human())

        # Caso 3: Humanos cruzando en cuadrado (De un lado a otro)
        elif rule == 'square_crossing':
            for i in range(human_num):
                self.humans.append(self.generate_square_crossing_human())

        # Caso 4: Humanos cruzando en círculo (Desde el borde hacia el centro)
        elif rule == 'circle_crossing':
            for i in range(human_num):
                self.humans.append(self.generate_circle_crossing_human())
        
        # Caso 5: Mezcla (Estáticos + Círculo)
        elif rule == 'circle_static':
            for i in range(human_num):
                if i < self.number_static_humans:
                    self.humans.append(self.generate_static_human())
                else:
                    self.humans.append(self.generate_circle_crossing_human())
        
        # Caso 6: Mezcla (Estáticos + Cuadrado) - Útil si quieres probar este modo
        elif rule == 'square_static':
            for i in range(human_num):
                if i < self.number_static_humans:
                    self.humans.append(self.generate_static_human())
                else:
                    self.humans.append(self.generate_square_crossing_human())

        else:
            raise ValueError("Rule '{}' doesn't exist".format(rule))

    def generate_fake_human(self):
        human = Human(self.config, 'humans')
        human.v_pref = 0
        while True:
            # add some noise to simulate all the possible cases robot could meet with human
            px = random.randint(40, 80)
            py = random.randint(60, 100)
            collide = False
            for agent in [self.robot] + self.humans:
                min_dist = human.radius + agent.radius + self.discomfort_dist
                if norm((px - agent.px, py - agent.py)) < min_dist or norm((px - agent.gx, py - agent.gy)) < min_dist:
                    collide = True
                    print(collide)
                    break    # jump out of 'for' loop
            if not collide:
                break        # jump out of 'while' loop
        human.set(px, py, px, py, 0, 0, 0)
        return human


    def generate_static_human(self):
        human = Human(self.config, 'humans')
        if self.randomize_attributes:
            human.sample_random_attributes()
        
        # Un humano estático no tiene velocidad preferida
        human.v_pref = 0
        
        while True:
            # --- NUEVO: FORZAR APARICIÓN EN EL PASILLO CENTRAL (S-SHAPE) ---
            # Elegimos aleatoriamente una de las 3 zonas transitables entre las L
            zone = random.choice([1, 2, 3])
            
            if zone == 1:
                # Zona 1: Hueco superior (Entrada Norte)
                px = random.uniform(-4.0, -1.0)
                py = random.uniform(5.5, 9.0)
            elif zone == 2:
                # Zona 2: Centro exacto del mapa
                px = random.uniform(-4.0, 4.0)
                py = random.uniform(-4.0, 4.0)
            else:
                # Zona 3: Hueco inferior (Entrada Sur)
                px = random.uniform(1.0, 4.0)
                py = random.uniform(-9.0, -5.5)
            # ---------------------------------------------------------------
            
            collide = False
            
            # 1. Chequeo de Paredes (Para asegurar que el radio no roce la pared)
            if self.check_collision_with_walls(px, py, human.radius):
                collide = True

            # 2. Chequeo con otros agentes (robot u otros humanos estáticos/dinámicos)
            if not collide:
                for agent in [self.robot] + self.humans:
                    min_dist = human.radius + agent.radius + self.discomfort_dist
                    # Verificamos la distancia a la posición actual (y a la meta, por si acaso)
                    if norm((px - agent.px, py - agent.py)) < min_dist or \
                       norm((px - agent.gx, py - agent.gy)) < min_dist:
                        collide = True
                        break
            
            if not collide:
                break # Encontramos una posición válida, salimos del bucle

        # Para un humano estático, su meta (gx, gy) es su misma posición inicial (px, py)
        human.set(px, py, px, py, 0, 0, 0)
        return human

    def generate_circle_crossing_human(self):
        human = Human(self.config, 'humans')
        if self.randomize_attributes:
            human.sample_random_attributes()
            
        circle_radius = 19.0 

        while True:
            # Generar ángulo aleatorio
            angle = random.random() * np.pi * 2
            
            px = circle_radius * np.cos(angle)
            py = circle_radius * np.sin(angle)
            
            collide = False
            
            # 1. Chequeo de Paredes (Crucial para no nacer dentro de los bloques de borde)
            if self.check_collision_with_walls(px, py, human.radius):
                collide = True
            
            # 2. Chequeo de Agentes
            if not collide:
                for agent in [self.robot] + self.humans:
                    min_dist = human.radius + agent.radius + self.discomfort_dist
                    if norm((px - agent.px, py - agent.py)) < min_dist or \
                       norm((px - agent.gx, py - agent.gy)) < min_dist:
                        collide = True
                        break
            
            if not collide:
                break
        
        gx = -px
        gy = -py
        
        human.set(px, py, gx, gy, 0, 0, 0)
        human.patrol_goals = [(px, py), (gx, gy)]
        human.current_goal_index = 1
        return human
        

    def generate_square_crossing_human(self):
        human = Human(self.config, 'humans')
        if self.randomize_attributes:
            human.sample_random_attributes()
            
        map_size = 20.0
        
        # Por seguridad, si el contador no existe lo creamos
        if not hasattr(self, 'special_humans_spawned'):
            self.special_humans_spawned = 0
            
        # --- LÓGICA DE LOS 2 HUMANOS CENTRALES (ZIG-ZAG) ---
        if self.special_humans_spawned == 0:
            # Humano 1: Nace Arriba, va hacia Abajo
            px, py = -2.5, 16.0    # Entra por el hueco superior
            gx, gy = 2.5, -16.0    # Su meta es salir por el hueco inferior
            self.special_humans_spawned += 1
            
        elif self.special_humans_spawned == 1:
            # Humano 2: Nace Abajo, va hacia Arriba
            px, py = 2.5, -16.0    # Entra por el hueco inferior
            gx, gy = -2.5, 16.0    # Su meta es salir por el hueco superior
            self.special_humans_spawned += 1
            
        else:
            # --- LÓGICA ORIGINAL PARA LOS DEMÁS HUMANOS (Laterales) ---
            while True:
                if random.random() > 0.5:
                    # Vertical por los lados
                    sign = -1 if random.random() > 0.5 else 1
                    side_sign = -1 if random.random() > 0.5 else 1
                    px = side_sign * random.uniform(11.0, 16.0) 
                    py = sign * map_size
                    gx = px
                    gy = -sign * map_size
                else:
                    # Horizontal por los lados
                    sign = -1 if random.random() > 0.5 else 1
                    side_sign = -1 if random.random() > 0.5 else 1
                    px = sign * map_size
                    py = side_sign * random.uniform(11.0, 16.0)
                    gx = -sign * map_size
                    gy = py

                # Verificar que no choquen al nacer
                if not self.check_collision_with_walls(px, py, human.radius):
                    break
        
        # Asignar posiciones
        human.set(px, py, gx, gy, 0, 0, 0)
        
        # Configurar el patrullaje infinito (ida y vuelta)
        human.patrol_goals = [(px, py), (gx, gy)]
        human.current_goal_index = 1
        
        return human
    
    def get_human_times(self):
        """
        Run the whole simulation to the end and compute the average time for human to reach goal.
        Once an agent reaches the goal, it stops moving and becomes an obstacle
        (doesn't need to take half responsibility to avoid collision).

        :return:
        """
        # centralized orca simulator for all humans
        if not self.robot.reached_destination():
            raise ValueError('Episode is not done yet')
        params = (10, 10, 5, 5)
        sim = rvo2.PyRVOSimulator(self.time_step, params[0],params[1],params[2],params[3], 0.3, 1)
        sim.addAgent(self.robot.get_position(), params[0],params[1],params[2],params[3], self.robot.radius, self.robot.v_pref,
                     self.robot.get_velocity())
        for human in self.humans:
            sim.addAgent(human.get_position(), params[0],params[1],params[2],params[3], human.radius, human.v_pref, human.get_velocity())


        max_time = 1000
        while not all(self.human_times):
            for i, agent in enumerate([self.robot] + self.humans):
                vel_pref = np.array(agent.get_goal_position()) - np.array(agent.get_position())
                if norm(vel_pref) > 1:
                    vel_pref /= norm(vel_pref)
                sim.setAgentPrefVelocity(i, tuple(vel_pref))
            sim.doStep()
            self.global_time += self.time_step
            if self.global_time > max_time:
                logging.warning('Simulation cannot terminate!')
            for i, human in enumerate(self.humans):
                if human.reached_destination():
                    self.human_times[i] = self.global_time
                    """if self.randomize_attributes:
                        goal = human.get_goal_position() # makes humans move continuously
                        new_goal = [-goal[0],-goal[1]]
                        human.set_goal_position(new_goal)
                        self.human_times[i] = 0"""
                    if self.train_val_sim == 'square_crossing' or self.test_sim == 'square_crossing':
                        goal = human.get_goal_position()
                        if goal[0] == self.block_area1[2][0] - human.radius - 1:
                            new_goal = [-self.circle_radius,goal[1]]
                        elif goal[0] == self.block_area2[0][0] + human.radius + 1:
                            new_goal = [self.circle_radius, goal[1]]
                        elif goal[1] == self.block_area1[2][1] - human.radius - 1:
                            new_goal = [goal[0], -self.circle_radius]
                        else:
                            new_goal = [goal[0], self.circle_radius]
                        human.set_goal_position(new_goal)
                    if self.train_val_sim == 'circle_crossing' or self.test_sim == 'circle_crossing':
                        goal = human.get_goal_position()
                        new_goal = [goal[1],goal[0]]
                        human.set_goal_position(new_goal)
                    elif self.train_val_sim == 'square_static' or self.test_sim == 'square_static':
                        if i >= 2:
                            goal = human.get_goal_position()
                            if goal[0] == self.circle_radius:
                                new_goal = [-goal[0],goal[1]]
                            else:
                                new_goal = [goal[0],-goal[1]]
                            human.set_goal_position(new_goal)
                    elif self.train_val_sim == 'circle_static' or self.test_sim == 'circle_static':
                        if i >= 2:
                            goal = human.get_goal_position()
                            if goal[0] == self.block_area1[2][0] - human.radius - 1:
                                new_goal = [-self.circle_radius,goal[1]]
                            elif goal[0] == self.block_area2[0][0] + human.radius + 1:
                                new_goal = [self.circle_radius, goal[1]]
                            elif goal[1] == self.block_area1[2][1] - human.radius - 1:
                                new_goal = [goal[0], -self.circle_radius]
                            else:
                                new_goal = [goal[0], self.circle_radius]
                            human.set_goal_position(new_goal)

            # for visualization
            self.robot.set_position(sim.getAgentPosition(0))
            for i, human in enumerate(self.humans):
                human.set_position(sim.getAgentPosition(i + 1))
            self.states.append([self.robot.get_full_state(), [human.get_full_state() for human in self.humans]])

        del sim
        return self.human_times

    def smooth_moving_average(self, waypoints, window=2, iterations=4):
        """
        Suaviza una ruta moviendo cada punto hacia el promedio de sus vecinos.
        Mantiene EXACTAMENTE la misma cantidad de puntos (waypoints).
        """
        if len(waypoints) < 3:
            return waypoints
            
        path = waypoints
        # Repetimos el proceso varias veces para "limar" más la esquina
        for _ in range(iterations):
            new_path = [path[0]] # Mantenemos la posición inicial exacta
            
            for i in range(1, len(path) - 1):
                # Tomamos los vecinos (ej. 2 puntos atrás y 2 adelante)
                start_idx = max(0, i - window)
                end_idx = min(len(path), i + window + 1)
                
                # Calculamos el promedio de X y de Y
                avg_x = sum(p[0] for p in path[start_idx:end_idx]) / (end_idx - start_idx)
                avg_y = sum(p[1] for p in path[start_idx:end_idx]) / (end_idx - start_idx)
                
                new_path.append((avg_x, avg_y))
                
            new_path.append(path[-1]) # Mantenemos la meta final exacta
            path = new_path
            
        return path

    def reset(self, number, phase='test', test_case=None):
        """
        Set px, py, gx, gy, vx, vy, theta for robot and humans
        :return:
        """
        
        self.gif_w_points = []
        self.dist_orient_wp = []
        self.rob_wp_vectors = []
        self.xs = []
        self.ys = []

        self.special_humans_spawned = 0
        
        if self.robot is None:
            raise AttributeError('robot has to be set!')
        assert phase in ['train', 'val', 'test']
        if test_case is not None:
            self.case_counter[phase] = test_case
        self.global_time = 0
        if phase == 'test':
            self.human_times = [0] * self.human_num
        else:
            self.human_times = [0] * (self.human_num if self.robot.policy.multiagent_training else 1)
        if not self.robot.policy.multiagent_training:
            self.train_val_sim = 'circle_crossing'

        """
        # Definir el modo de simulación basado en el número de episodio (Ciclo de 5)
        remainder = number % 5
        
        if remainder == 0:
            # 1. Primer episodio: Sin humanos
            self.train_val_sim = 'no'
            self.test_sim = 'no'
            
        elif remainder == 1:
            # 2. Segundo episodio: Estáticos en los pasillos + Cuadrado
            # (Asegúrate de tener implementado 'square_static' en generate_random_human_position)
            self.train_val_sim = 'square_static'
            self.test_sim = 'square_static'
            
        elif remainder == 2:
            # 3. Tercer episodio: Cruce recto (Hashtag)
            self.train_val_sim = 'square_crossing'
            self.test_sim = 'square_crossing'
            
        elif remainder == 3:
            # 4. Cuarto episodio: Estáticos + Cruce Circular (Esquinas)
            self.train_val_sim = 'circle_static'
            self.test_sim = 'circle_static'
            
        elif remainder == 4:
            # 5. Quinto episodio: Cruce Circular (Esquinas)
            self.train_val_sim = 'circle_crossing'
            self.test_sim = 'circle_crossing'
        """

        # Definir el modo de simulación basado en el número de episodio (Ciclo de 3)
        remainder = number % 3
        
        if remainder == 0:
            # Escenario 1 original: Sin humanos
            self.train_val_sim = 'no'
            self.test_sim = 'no'
            
        elif remainder == 1:
            # Escenario 3 original: Cruce recto (Hashtag)
            self.train_val_sim = 'square_crossing'
            self.test_sim = 'square_crossing'
            
        elif remainder == 2:
            # Escenario 4 original: Estáticos + Cruce Circular (Esquinas)
            self.train_val_sim = 'circle_static'
            self.test_sim = 'square_static'

        if self.config.get('humans', 'policy') == 'trajnet':
            raise NotImplementedError
        else:
            counter_offset = {'train': self.case_capacity['val'] + self.case_capacity['test'],
                              'val': 0, 'test': self.case_capacity['val']}
            self.initial_robot_px = 15.0
            self.initial_robot_py = -15.0
            self.robot_gx = -15.0
            self.robot_gy = 15.0

            md1 = point_to_segment_dist(self.lower_center[0], -self.small_radius, self.big_radius, -self.small_radius, self.initial_robot_px, self.initial_robot_py) 
            md2 = point_to_segment_dist(self.lower_center[0], -self.big_radius, self.big_radius, -self.big_radius, self.initial_robot_px, self.initial_robot_py)
            min_distance = min(md1, md2)
            #print('Min distance: ', min_distance)
            # Short path
            s_start = (self.initial_robot_px, self.initial_robot_py)
            ##print('Robot start position: ', s_start)
            s_goal = (self.robot_gx, self.robot_gy)

            astar = AStar(s_start, s_goal, "euclidean")
            self.short_path, visited = astar.searching()
            self.number_of_steps = 40 # 1 Means that the only existing way point is the goal
            step_len = len(self.short_path)//self.number_of_steps
            self.w_points = []
            
            for i in range(1, self.number_of_steps):
                self.w_points.append(self.short_path[i*step_len])

            self.w_points = self.w_points[::-1]
            self.w_points.append(s_goal)

            temp_w_points = [s_start] + self.w_points
            smoothed = self.smooth_moving_average(temp_w_points, window=2, iterations=4)
            self.w_points = smoothed[1:]

            self.curr_wp = len(self.w_points)
            print('Length of w_points:', self.curr_wp)#
            self.all_w_points = self.w_points[:]
            
            if len(self.w_points) >= 1:
                self.robot_direction = get_agent_direction(np.array(self.w_points[0]), np.array([self.initial_robot_px, self.initial_robot_py]))
            else:
                self.robot_direction = get_agent_direction(np.array([self.robot_gx, self.robot_gy]), np.array([self.initial_robot_px, self.initial_robot_py]))
            ##print('Robot Direction {}'.format(self.robot_direction))
            ##print('Short Path Lenght: ', len(self.short_path))
            ##print('Way points selected: ', [[round(point[0], 2), round(point[1], 2)] for point in self.w_points])
            ##print('Robot Goal Position: ', robot_gx, robot_gy)
            #self.robot.set(self.initial_robot_px, self.initial_robot_py, robot_gx, robot_gy, 0, 0, np.pi / 2)

            self.robot.set(
            self.initial_robot_px, 
            self.initial_robot_py, 
            self.w_points[0][0], 
            self.w_points[0][1], 
            0, 
            0, 
            3 * np.pi / 4,   # <--- AQUÍ ESTÁ EL CAMBIO (Antes era np.pi / 2)
            min_distance
            )

            #self.gif_w_points.append(self.w_points)
            #self.dist_orient_wp.append((self.robot_direction, norm(self.w_points[0][0] - self.initial_robot_px) if self.robot_direction == 'h' else norm(self.w_points[0][1] - self.initial_robot_py)))
            #print('Min distance saved', self.robot.min_dist)
            #print('Robot: ', self.robot)
            
            if self.case_counter[phase] >= 0:
                
                if phase in ['train', 'val']:
                    np.random.seed(counter_offset[phase] + self.case_counter[phase]) #training
                    human_num = self.human_num if self.robot.policy.multiagent_training else 1
                    self.generate_random_human_position(human_num=human_num, rule=self.train_val_sim)

                else:
                    np.random.seed(counter_offset[phase] + self.case_counter[phase]) #testing in the same scenarios 
                    random.seed(counter_offset[phase] + self.case_counter[phase]) #testing in the same scenarios
                    self.generate_random_human_position(human_num=self.human_num, rule=self.test_sim)
                # case_counter is always between 0 and case_size[phase]
                self.case_counter[phase] = (self.case_counter[phase] + 1) % self.case_size[phase]
            else:
                assert phase == 'test'
                if self.case_counter[phase] == -1:
                    # for debugging purposes
                    self.human_num = 3
                    self.humans = [Human(self.config, 'humans') for _ in range(self.human_num)]
                    self.humans[0].set(0, -6, 0, 5, 0, 0, np.pi / 2)
                    self.humans[1].set(-5, -5, -5, 5, 0, 0, np.pi / 2)
                    self.humans[2].set(5, -5, 5, 5, 0, 0, np.pi / 2)
                else:
                    raise NotImplementedError

        for agent in [self.robot] + self.humans:
            agent.time_step = self.time_step
            agent.policy.time_step = self.time_step

        self.states = list()
        if hasattr(self.robot.policy, 'action_values'):
            self.action_values = list()
        if hasattr(self.robot.policy, 'get_attention_weights'):
            self.attention_weights = list()

        # get current observation
        if self.robot.sensor == 'coordinates':
            ob = [human.get_observable_state() for human in self.humans]
        elif self.robot.sensor == 'RGB':
            raise NotImplementedError

        # INYECTAR OBSTÁCULOS EN LA POLÍTICA DE LOS HUMANOS
        for human in self.humans:
            # Asignamos la lista de vértices a la política del humano
            human.policy.obstacles = self.obstacles_vertices

        return ob

    def onestep_lookahead(self, action):
        #print('One step look ahead called')
        if len(self.w_points) != self.curr_wp:
            print('Length of w_points:', len(self.w_points))#
        return self.step(action, update=False)

    def step(self, action, update=True):
        """
        Compute actions for all agents, detect collision, update environment and return (ob, reward, done, info)

        """
        human_actions = []
        for human in self.humans:
            # observation for humans is always coordinates
            ob = [other_human.get_observable_state() for other_human in self.humans if other_human != human]
            if self.robot.visible:
                ob += [self.robot.get_observable_state()]
            human_actions.append(human.act(ob))
    
        # collision detection
        dmin = float('inf')
        collision = False
        collision_wall = False
        # --- 1. CALCULAR POSICIÓN FUTURA (Recuperando next_px y next_py) ---
        if self.robot.kinematics == 'holonomic':
            next_px = self.robot.px + action.vx * self.time_step
            next_py = self.robot.py + action.vy * self.time_step
        else:
            next_px = self.robot.px + action.v * np.cos(action.r + self.robot.theta) * self.time_step
            next_py = self.robot.py + action.v * np.sin(action.r + self.robot.theta) * self.time_step

        # --- 2. VERIFICAR COLISIÓN CON LOS 5 OBSTÁCULOS ---
        r = self.robot.radius
        
        # --- 2. VERIFICAR COLISIÓN CON OBSTÁCULOS (L1, L2 y Bordes) ---
        r = self.robot.radius
        collision_wall = False
        
        # Para facilitar la lógica, definimos colisión como estar dentro de los rangos
        # expandidos por el radio del robot 'r'.
        
        x, y = next_px, next_py
        
        # --- L1 (Izquierda) ---
        # Parte Vertical: x en [-10, -5], y en [-10, 10]
        if (-10-r < x < -5+r) and (-10-r < y < 10+r): collision_wall = True
        # Parte Horizontal Baja: x en [-5, 0], y en [-10, -5]
        if (-5-r < x < 0+r) and (-10-r < y < -5+r): collision_wall = True
        
        # --- L2 (Derecha) ---
        # Parte Vertical: x en [5, 10], y en [-10, 10]
        if (5-r < x < 10+r) and (-10-r < y < 10+r): collision_wall = True
        # Parte Horizontal Alta: x en [0, 5], y en [5, 10]
        if (0-r < x < 5+r) and (5-r < y < 10+r): collision_wall = True

        # --- BORDES (Se mantienen igual) ---
        # Arriba: x[-7, 7], y[17.5, 20]
        if (-7-r < x < 7+r) and (17.5-r < y < 20+r): collision_wall = True
        # Abajo: x[-7, 7], y[-20, -17.5]
        if (-7-r < x < 7+r) and (-20-r < y < -17.5+r): collision_wall = True
        # Derecha: x[17.5, 20], y[-7, 7]
        if (17.5-r < x < 20+r) and (-7-r < y < 7+r): collision_wall = True
        # Izquierda: x[-20, -17.5], y[-7, 7]
        if (-20-r < x < -17.5+r) and (-7-r < y < 7+r): collision_wall = True

        # --- 3. VERIFICAR LÍMITES DEL MAPA (Donde tenías el error) ---
        map_limit = 20.0
        if abs(next_px) > map_limit or abs(next_py) > map_limit:
            collision_wall = True

        # collision detection between humans
        human_num = len(self.humans)
        for i in range(human_num):
            for j in range(i + 1, human_num):
                dx = self.humans[i].px - self.humans[j].px
                dy = self.humans[i].py - self.humans[j].py
                dist = (dx ** 2 + dy ** 2) ** (1 / 2) - self.humans[i].radius - self.humans[j].radius
                if dist < 0:
                    # detect collision but don't take humans' collision into account
                    logging.debug('Collision happens between humans in step()')

        # check if reaching the goal
        #end_position = np.array(self.robot.compute_position(action, self.time_step))
        ##start_dg = norm(self.robot.get_position() - np.array(self.robot.get_goal_position()))
        #end_dg = norm(end_position - np.array(self.robot.get_goal_position()))
        #reaching_goal = end_dg < self.robot.radius
        #position_variation = norm(end_position - self.robot.get_position())
        #reward = 0
	
        # check if another another robot arrive the goal
        #another_won = False
        #for i, human in enumerate(self.humans):
        #    print(self.static_humans)
        #    if i >= self.static_humans:
        #        another_won = norm(np.array(human.get_position()) - np.array(human.get_goal_position())) < human.radius
                #end_position = np.array(human.compute_position(action, self.time_step))
                #start_dg = norm(human.get_position() - np.array(human.get_goal_position())) < human.radius
                #end_dg = norm(end_position - np

	    # calculate the closest distance between robot and humans
        static_dmin = float('inf')
        dynamic_dmin = float('inf')
        R_danger = 0
        R_goal = 0
        R_collision = 0
        R_stop = 0
        dot_prod = 0
        R_col_wall = 0
        timeout = 0
        for i, human in enumerate(self.humans):
            if (human.vx == 0 and human.vy == 0):
                s_px = human.px - self.robot.px
                s_py = human.py - self.robot.py
                if self.robot.kinematics == 'holonomic':
                    s_vx = human.vx - action.vx
                    s_vy = human.vy - action.vy
                else:
                    s_vx = human.vx - action.v * np.cos(action.r + self.robot.theta)
                    s_vy = human.vy - action.v * np.sin(action.r + self.robot.theta)
                s_ex = s_px + s_vx * self.time_step
                s_ey = s_py + s_vy * self.time_step
                # closest distance between boundaries of two agents
                static_closest = point_to_segment_dist(s_px, s_py, s_ex, s_ey, 0, 0) - human.radius - self.robot.radius
                if static_closest < static_dmin:
                    static_dmin = static_closest
            else:
                d_px = human.px - self.robot.px
                d_py = human.py - self.robot.py
                if self.robot.kinematics == 'holonomic':
                    d_vx = human.vx - action.vx
                    d_vy = human.vy - action.vy
                else:
                    d_vx = human.vx - action.v * np.cos(action.r + self.robot.theta)
                    d_vy = human.vy - action.v * np.sin(action.r + self.robot.theta)
                d_ex = d_px + d_vx * self.time_step
                d_ey = d_py + d_vy * self.time_step
                # closest distance between boundaries of two agents
                dynamic_closest = point_to_segment_dist(d_px, d_py, d_ex, d_ey, 0, 0) - human.radius - self.robot.radius
                if dynamic_closest < dynamic_dmin:
                    closest_index = i
                    dynamic_dmin = dynamic_closest
                clo_rel_po = [self.robot.px - self.humans[closest_index].px, self.robot.py - self.humans[closest_index].py]
                clo_rel_ve = [self.robot.vx - self.humans[closest_index].vx, self.robot.vy - self.humans[closest_index].vy]
                dot_prod = np.dot(clo_rel_po, clo_rel_ve)
        
        #Update the way points in self.w_points and save its value before the elimination for R_wp calculation
        self.curr_wp = len(self.w_points)
        ##print('Robot Direction {}'.format(self.robot_direction))
        #self.gif_w_points.append(self.w_points)
        if len(self.w_points) >= 1 and update:
            self.dist_orient_wp.append((self.robot_direction, abs(self.robot.get_position()[0] - self.w_points[0][0]) if self.robot_direction == 'h' else abs(self.robot.get_position()[1] - self.w_points[0][1])))
            
            if self.robot_direction == 'h':
                if abs(self.robot.get_position()[0] - self.w_points[0][0]) < self.robot.v_pref*self.time_step + self.robot.radius + 1.2: 
                    # v_pref*time_step is the max distance a robot can reach a sub goal (way point) in one step, + robot.radius takes into account the farest point of the robot and +1.5 is a clearance 
                    ##print('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')
                    self.w_points = self.w_points[1:] if len(self.w_points) >= 2 else self.w_points[:]
                    self.robot_direction = get_agent_direction(np.array(self.w_points[0]), np.array(self.robot.get_position())) 
            
            if self.robot_direction == 'v':
                if abs(self.robot.get_position()[1] - self.w_points[0][1]) < self.robot.v_pref*self.time_step + self.robot.radius + 1.2:
                    ##print('bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb')
                    self.w_points = self.w_points[1:] if len(self.w_points) >= 2 else self.w_points[:]
                    self.robot_direction = get_agent_direction(np.array(self.w_points[0]), np.array(self.robot.get_position()))
            
            self.gif_w_points.append(self.w_points)
            self.rob_wp_vectors.append((self.robot.get_position(), self.w_points[0]))
            
            rwp_vec = np.array(self.w_points[0]) - np.array(self.robot.get_position())
            self.xs.append(abs(rwp_vec[0]))
            self.ys.append(abs(rwp_vec[1]))
        
        if len(self.w_points) < 1 and update:
            self.dist_orient_wp.append(('g', abs(self.robot.get_position()[0] - self.robot.get_position_goal()[0][0]) if self.robot_direction == 'h' else abs(self.robot.get_position()[1] - self.robot.get_position_goal()[0][1])))
            self.gif_w_points.append(self.w_points)
            self.rob_wp_vectors.append((self.robot.get_position(), self.robot.get_goal_position()))
            
            rwp_vec = np.array(self.robot.get_goal_position()) - np.array(self.robot.get_position())
            self.xs.append(abs(rwp_vec[0]))
            self.ys.append(abs(rwp_vec[1]))

        # check if reaching the goal
        end_position = np.array(self.robot.compute_position(action, self.time_step))
        start_dg = norm(self.robot.get_position() - np.array(self.robot.get_goal_position()))
        end_dg = norm(end_position - np.array((self.robot_gx, self.robot_gy))) # self.robot.get_goal_position()
        
        # Margen de tolerancia para llegar a la meta ---
        goal_tolerance = 0.5  # Puedes aumentar o reducir este valor en metros
        reaching_goal = end_dg < (self.robot.radius + goal_tolerance)
        # ---------------------------------------------------------
        
        position_variation = norm(end_position - self.robot.get_position())
        reward = 0
        
        #self.gif_w_points.append(self.w_points)
        #self.rob_wp_vectors.append((self.robot.get_position(), self.w_points[0]))

        # Check if the robot follows the shortest path while getting closer to every way point
        ##print('Way points len: ', len(self.w_points))
        ##print('Way points: ', [[round(point[0], 2), round(point[1], 2)] for point in self.w_points])
        R_way_point_dist = 0
        
        next_pos = np.array(self.robot.compute_position(action, self.time_step))
        curr_pos = np.array(self.robot.get_position())
        
        if len(self.w_points) >= 1:
            next_wp = np.array(self.w_points[0])
        else:
            next_wp = np.array((self.robot_gx, self.robot_gy))

        dist_next_p = norm(next_pos - next_wp)
        dist_curr_p = norm(curr_pos - next_wp)

        if dist_next_p < dist_curr_p:
            R_way_point_dist = 0.05
        else:
            R_way_point_dist = -0.05

        # Check if the robot follows the direction to the closest way point
        R_way_point_dir = 0

        # Unit vector from the robot position to the next way point 
        rob_wp_uni_vector = get_unit_vector(np.array(self.w_points[0]), np.array(self.robot.get_position()))
        rob_dir_uni_vector = get_agent_unit_vector(self.robot)
        R_way_point_dir = get_dir_wp_reward(rob_wp_uni_vector, rob_dir_uni_vector)*0.1
        ##print('Unit Vector to closest way point: ', rob_wp_uni_vector)
        ##print('Unit Vector in the rebots direction: ', rob_dir_uni_vector)
        ##print('Reward to follow the way point: ', R_way_point_dir)

        # check whether robot is stopped or reversing
        is_stopped = False
        R_stop_t = 0
        R_reverse = 0  # <--- NUEVA RECOMPENSA (CASTIGO) POR REVERSA
        
        if self.robot.kinematics == 'holonomic':
            if norm([action.vx, action.vy]) < 0.01:
                is_stopped = True
                R_stop_t = -0.01
        else:
            # Si la velocidad es casi 0 (entre -0.01 y 0.01), está quieto
            if abs(action.v) < 0.01:
                is_stopped = True
                R_stop_t = -0.01
            # Si la velocidad es claramente negativa, está en reversa
            elif action.v <= -0.01:
                # Castigo pequeño para que prefiera ir hacia adelante
                # Debe ser menor que el castigo por chocar la pared (-25)
                R_reverse = -0.1


        r_danger_r = False
        if static_dmin <= self.R_safe:
            R_danger = -0.015
            r_danger_r = True

        if dynamic_dmin < self.R_min:
            R_danger = -0.015
            r_danger_r = True

        if not r_danger_r:
            R_danger = 0.0

        left_path = 0
        if len(self.w_points) > 1:
            left_path = norm(np.array(self.w_points[0]) - np.array(self.robot.get_position())) - self.robot.radius #end_dg - self.robot.radius
            for i in range(len(self.w_points) - 1):
                left_path = left_path + norm(np.array(self.w_points[i]) - np.array(self.w_points[i+1]))
        else:
            left_path = norm(np.array(self.robot.get_position()) - np.array(self.robot.get_goal_position())) - self.robot.radius
        position = self.robot.get_position()

        # --- NUEVA LÓGICA: PENALIZAR CRUZARSE FRENTE AL HUMANO (SOCIAL NAVIGATION) ---
        R_cross_path = 0.0
        lookahead_time = 1.0  # Cuántos segundos hacia el futuro miramos la trayectoria del humano
        social_margin = 0.4   # Metros de respeto a los lados de la trayectoria del humano

        # Calculamos dónde estará el robot en el próximo instante
        next_pos = np.array(self.robot.compute_position(action, self.time_step))

        for human in self.humans:
            # Solo nos importan los humanos que están caminando (no los estáticos)
            human_speed = math.hypot(human.vx, human.vy)
            if human_speed > 0.1:
                # 1. ¿Está el robot por delante o por detrás del humano?
                rx_rel = next_pos[0] - human.px
                ry_rel = next_pos[1] - human.py
                
                # El producto punto nos dice si el robot está en el hemisferio frontal del humano
                dot_product = rx_rel * human.vx + ry_rel * human.vy
                
                if dot_product > 0:  # Si es mayor a 0, el robot está ENFRENTE del humano
                    # 2. Proyectar la trayectoria futura del humano como una línea
                    future_hx = human.px + human.vx * lookahead_time
                    future_hy = human.py + human.vy * lookahead_time
                    
                    # 3. Calcular la distancia del robot a esa línea futura
                    dist_to_future_path = point_to_segment_dist(
                        human.px, human.py, future_hx, future_hy, next_pos[0], next_pos[1]
                    )
                    
                    # 4. Si el robot invade ese pasillo imaginario, lo castigamos
                    if dist_to_future_path < (self.robot.radius + human.radius + social_margin):
                        # Castigo proporcional: mientras más se cruce, más pierde.
                        R_cross_path -= 0.02
        # ---------------------------------------------------------------------------

        # --- CORRECCIÓN PAREDES FANTASMAS ---
        R_wall_min_dist = 0.0
        min_wall_bool = False

        m_dist = 10.0
        
        # Opcional: Si en el futuro quieres añadir un castigo progresivo por 
        # acercarse a las "L" sin chocar, deberás programarlo aquí usando 
        # las coordenadas rectas de las L, no arcos. Por ahora, dejarlo en 0 es lo más seguro.
            
        #R_forward = 0.1/(1 + math.exp(len(self.w_points) - 5)) if len(self.w_points) < 10 else -0.1
        value_per_wp = 0.075
        wp_func = lambda x : -value_per_wp*(x - self.number_of_steps) # 2.25 is the maximum reward when ther is 1 way point left
        R_wp = wp_func(len(self.w_points)) if self.curr_wp != len(self.w_points) else 0
        #R_forward = ((1.0/3)*(math.exp(-(1.0/2)*len(self.w_points)) + 3.0) - 0.07)*0.05
	
        #if end_dg - start_dg < -0.01:
        #    R_forward = 0.01
        #else:
        #    R_forward = -0.01
	
	    #check if robot keeps moving
        new_position = np.array(self.robot.compute_position(action, self.time_step))
        position_variation = norm(new_position - self.robot.get_position())

        if position_variation > 0.02:
            R_km = 0.0
        else:
            R_km = -0.1

        if reaching_goal:
            done = True
            info = ReachGoal()
            R_goal = self.success_reward
            left_path = 0
        elif collision_wall:
            done = True
            R_col_wall = self.collision_wall_penalty
            info = CollisionWall()
	        #R_for = 3*(1 / (1+np.exp(3*end_dg-5.5)))**0.1
        elif collision:
            done = True
            info = Collision()
            R_collision = self.collision_penalty
	        #R_for += 3*(1 / (1+np.exp(3*end_dg-5.5)))**0.1
            #elif another_won:
           #    done = True
            #    info = Loser()
        elif self.global_time >= self.time_limit - 1:
            done = True
            info = Timeout()
            timeout = -25
	        #R_for += 3*(1 / (1+np.exp(3*end_dg-5.5)))**0.1
        else:
            done = False
            info = Nothing()
        
        # Añadimos R_cross_path a la suma total
        reward = R_danger + R_goal + R_collision + R_km + R_col_wall + R_wall_min_dist + R_way_point_dist + R_wp + timeout + R_reverse + R_stop_t + R_cross_path
        
        # Lo añadimos al diccionario para el registro de métricas
        reward_values = {
            "Total Reward": reward, "R_dan": R_danger, "R_goal": R_goal,
            "R_col": R_collision, "R_km": R_km, "R_col_wall": R_col_wall, 
            "R_wall_min_dist": R_wall_min_dist, "R_way_point_dist": R_way_point_dist, 
            "R_wp": R_wp, "timeout": timeout, "R_rev": R_reverse, 
            "R_cross": R_cross_path
        }
        
        if update:
            # store state, action value and attention weights
            self.states.append([self.robot.get_full_state(), [human.get_full_state() for human in self.humans]])
            if hasattr(self.robot.policy, 'action_values'):
                self.action_values.append(self.robot.policy.action_values)
            if hasattr(self.robot.policy, 'get_attention_weights'):
                self.attention_weights.append(self.robot.policy.get_attention_weights())

            # update all agents
            # Commented zone is to calculate the shortest distance to the goal, which is a line
            #segment_x1 = -self.lane_x2_coord + 1 #-21
            #segment_x2 = -self.lane_x2_coord + 1 #-21
            #segment_y1 = self.lane_y_coord #3.5
            #segment_y2 = -self.lane_y_coord #3.5
            #posr_x, posr_y = self.robot.get_position()
            #goal_x, goal_y = nearest_point_on_segment(segment_x1, segment_y1, segment_x2, segment_y2, posr_x, posr_y)
            self.robot.step(action, m_dist)#, goal_x, goal_y)
            if self.robot.get_goal_position()[0] != self.w_points[0][0] or self.robot.get_goal_position()[1] != self.w_points[0][1] and self.w_points is not None:
                ##print('Cambio next way point')
                self.robot.set_goal_position((self.w_points[0][0], self.w_points[0][1]))
                ##print(self.robot.get_goal_position())
            if self.w_points is None:
                ##print('Cambio a meta final')
                self.robot.set_goal_position((-self.big_radius + 2.6, 29.0))
            # Change goal position of the robot
            #r_pos = self.robot.get_position()
            #if r_pos[0] < -4 and r_pos[0] > -5: #r_pos[1] > -9 and r_pos[1] < -8:
            #    robot_gy = 5
            #    self.robot.set_goal_position((random.uniform(np.sqrt((self.small_radius + self.robot.radius + self.discomfort_dist)**2 - (robot_gy - self.lower_center[1])**2) + self.lower_center[0], np.sqrt((self.big_radius - self.robot.radius - self.discomfort_dist)**2 - (robot_gy - self.lower_center[1])**2) + self.lower_center[0]), robot_gy))
            #    print(self.robot.get_goal_position())

            #if r_pos[1] > 2 and r_pos[1] < 4:
            #    robot_gy = 14
            #    self.robot.set_goal_position((random.uniform(np.sqrt((self.small_radius + self.robot.radius + self.discomfort_dist)**2 - (robot_gy - self.upper_center[1])**2) + self.upper_center[0], np.sqrt((self.big_radius - self.robot.radius - self.discomfort_dist)**2 - (robot_gy - self.upper_center[1])**2) + self.upper_center[0]), robot_gy))
            #    print(self.robot.get_goal_position())

            #if r_pos[1] > 11 and r_pos[1] < 13:
            #    robot_gy = 30
            #    self.robot.set_goal_position((random.uniform(np.sqrt((self.small_radius + self.robot.radius + self.discomfort_dist)**2 - (robot_gy - self.upper_center[1])**2) + self.upper_center[0], np.sqrt((self.big_radius - self.robot.radius - self.discomfort_dist)**2 - (robot_gy - self.upper_center[1])**2) + self.upper_center[0]), robot_gy))
            #    print(self.robot.get_goal_position())

            #if r_pos[1] > 27 and r_pos[1] < 29:
            #    self.robot.set_goal_position((-self.big_radius + 3.6, random.uniform(self.big_radius + 2*self.small_radius + self.robot.radius + self.discomfort_dist, 2*self.big_radius + self.small_radius - self.robot.radius - self.discomfort_dist)))
            #    print(self.robot.get_goal_position())

            #print(self.robot.get_goal_position())
            # ... (dentro de if update:) ...

            for i, human_action in enumerate(human_actions):
                self.humans[i].step(human_action)

            self.global_time += self.time_step
            for i, human in enumerate(self.humans):
                
                # Si el humano llegó a su destino...
                if human.reached_destination():
                    # (Opcional) Guardar tiempo
                    self.human_times[i] = self.global_time 
                    
                    # SI TIENE PATRULLAJE ASIGNADO (Ida y Vuelta)
                    if hasattr(human, 'patrol_goals'):
                        # 1. Cambiamos el índice (de 0 a 1, o de 1 a 0)
                        human.current_goal_index = 1 - human.current_goal_index
                        
                        # 2. Obtenemos las coordenadas de la nueva meta
                        new_goal = human.patrol_goals[human.current_goal_index]
                        
                        # 3. Asignamos la nueva meta
                        human.set_goal_position(new_goal)

            # compute the observation
            if self.robot.sensor == 'coordinates':
                ob = [human.get_observable_state() for human in self.humans]
            elif self.robot.sensor == 'RGB':
                raise NotImplementedError
        else:
            if self.robot.sensor == 'coordinates':
                ob = [human.get_next_observable_state(action) for human, action in zip(self.humans, human_actions)]
            elif self.robot.sensor == 'RGB':
                raise NotImplementedError

        return ob, reward, done, info, reward_values, left_path, position, is_stopped

    def render(self, mode='human', output_file=None, title=None, test_case=None, info=None, total_time=None):
        print('render starts')
        from matplotlib import animation
        import matplotlib.pyplot as plt
        from matplotlib.patches import Wedge
        from matplotlib.patches import Rectangle
        plt.rcParams['animation.ffmpeg_path'] = '/usr/bin/ffmpeg'
        #matplotlib.use("Agg") #download the video

        # Esto evita el UnboundLocalError si falla el parseo del título
        plot_title = ''
        model_name = "ORCA"  # Valor por defecto
        epsilon_dec = 0      # Valor por defecto

        x_offset = 0.11
        y_offset = 0.11
        cmap = plt.cm.get_cmap('hsv', 10)
        robot_color = 'black'
        goal_color = 'orange'
        arrow_color = 'seagreen'
        arrow_style = patches.ArrowStyle("->", head_length=2, head_width=2)
        arrow_rob_wp = 'gray'

        if mode == 'human':
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.set_xlim(-4, 4)
            ax.set_ylim(-4, 4)
            for human in self.humans:
                human_circle = plt.Circle(human.get_position(), human.radius, fill=False, color='b')
                ax.add_artist(human_circle)
            ax.add_artist(plt.Circle(self.robot.get_position(), self.robot.radius, fill=True, color='r'))
            plt.show()
        elif mode == 'traj':
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.tick_params(labelsize=16)
            ax.set_xlim(-5, 5)
            ax.set_ylim(-5, 5)
            ax.set_xlabel('x(m)', fontsize=16)
            ax.set_ylabel('y(m)', fontsize=16)

            robot_positions = [self.states[i][0].position for i in range(len(self.states))]
            human_positions = [[self.states[i][1][j].position for j in range(len(self.humans))]
                               for i in range(len(self.states))]
            for k in range(len(self.states)):
                if k % 4 == 0 or k == len(self.states) - 1:
                    robot = plt.Circle(robot_positions[k], self.robot.radius, fill=True, color=robot_color)
                    humans = [plt.Circle(human_positions[k][i], self.humans[i].radius, fill=False, color=cmap(i))
                              for i in range(len(self.humans))]
                    ax.add_artist(robot)
                    for human in humans:
                        ax.add_artist(human)
                # add time annotation
                global_time = k * self.time_step
                if global_time % 4 == 0 or k == len(self.states) - 1:
                    agents = humans + [robot]
                    times = [plt.text(agents[i].center[0] - x_offset, agents[i].center[1] - y_offset,
                                      '{:.1f}'.format(global_time),
                                      color='black', fontsize=14) for i in range(self.human_num + 1)]
                    for time in times:
                        ax.add_artist(time)
                if k != 0:
                    nav_direction = plt.Line2D((self.states[k - 1][0].px, self.states[k][0].px),
                                               (self.states[k - 1][0].py, self.states[k][0].py),
                                               color=robot_color, ls='solid')
                    human_directions = [plt.Line2D((self.states[k - 1][1][i].px, self.states[k][1][i].px),
                                                   (self.states[k - 1][1][i].py, self.states[k][1][i].py),
                                                   color=cmap(i), ls='solid')
                                        for i in range(self.human_num)]
                    ax.add_artist(nav_direction)
                    for human_direction in human_directions:
                        ax.add_artist(human_direction)
            plt.legend([robot], ['Robot'], fontsize=16)
            plt.show()
        elif mode == 'video':
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.tick_params(labelsize=16)
            
            # Ajustar zoom al nuevo mapa 24x24 (-12 a 12)
            ax.set_xlim(-20, 20) 
            ax.set_ylim(-20, 20)
            ax.set_aspect('equal')
            ax.set_xlabel('x position (m)', fontsize=16)
            ax.set_ylabel('y position (m)', fontsize=16)
            
            plot_title = ''
            if title is not None:
                try:
                    model_title_parts = title.split('_')
                    
                    # Caso 1: Título largo de entrenamiento (ej: sarl_2000_0.5)
                    if len(model_title_parts) >= 3:
                        model_name = model_title_parts[-1].upper()
                        # Usamos regex para sacar el número
                        epsilon_dec = int(re.findall(r'\d+', model_title_parts[2])[0])
                        plot_title = f'{model_name}: {epsilon_dec}'
                    
                    # Caso 2: Título corto (ej: output, orca, test)
                    else:
                        model_name = title.upper()
                        plot_title = model_name
                        
                except Exception as e:
                    # Si algo falla, mantenemos los valores por defecto "ORCA" y "0"
                    print(f"Warning: No se pudo parsear el título '{title}'. Usando valores por defecto.")
                    plot_title = title if title else "ORCA"
                
            if test_case is not None:
                plot_title = plot_title + ' - Test number: ' + str(test_case)
                
            if info is not None:
                plot_title = plot_title + ' - ' + str(info)
                
            if total_time is not None:
                plot_title = plot_title + ' - Time: ' + str(total_time) + 's'
            
            ax.set_title(plot_title)
            
            # --- DIBUJO DE LOS 5 OBSTÁCULOS ---
            wall_color = "lightgray"
            edge_color = "red"
            
            # --- DIBUJAR L1 (Izquierda) ---
            l1_coords = [(-10, -10), (0, -10), (0, -5), (-5, -5), (-5, 10), (-10, 10)]
            ax.add_artist(Polygon(l1_coords, facecolor=wall_color, edgecolor=edge_color))

            # --- DIBUJAR L2 (Derecha) ---
            l2_coords = [(5, -10), (10, -10), (10, 10), (0, 10), (0, 5), (5, 5)]
            ax.add_artist(Polygon(l2_coords, facecolor=wall_color, edgecolor=edge_color))

            # --- DIBUJAR BORDES (Rectángulos) ---
            ax.add_artist(Rectangle((-7, 17.5), 14, 2.5, facecolor=wall_color, edgecolor=edge_color))   # Arriba
            ax.add_artist(Rectangle((-7, -20), 14, 2.5, facecolor=wall_color, edgecolor=edge_color))    # Abajo
            ax.add_artist(Rectangle((17.5, -7), 2.5, 14, facecolor=wall_color, edgecolor=edge_color))   # Derecha
            ax.add_artist(Rectangle((-20, -7), 2.5, 14, facecolor=wall_color, edgecolor=edge_color))    # Izquierda
            
            # --- DIBUJO DEL PATH (CAMINO A*) ---
            x_sp = []
            y_sp = []
            # Usamos self.all_w_points porque contiene la ruta final de 40 puntos ya suavizada
            if hasattr(self, 'all_w_points') and self.all_w_points:
                for i, j in self.all_w_points:
                    x_sp.append(i)
                    y_sp.append(j)
                ax.plot(x_sp, y_sp, linewidth=3, color='magenta')
            
            # --- ROBOT Y GOAL ---
            robot_positions = [state[0].position for state in self.states]
            robot_goals = [state[0].goal_position for state in self.states]

            robot = plt.Circle(robot_positions[0], self.robot.radius, fill=False, color=robot_color)
            robot_legend = mlines.Line2D([0], [4], color=robot_color, marker='o', linestyle='None', markersize=15, label='Robot')
            
            gx, gy = self.robot_gx, self.robot_gy
            goal = mlines.Line2D([gx], [gy], color=goal_color, marker='*', linestyle='None', markersize=20, label='Goal')
            goal_legend = mlines.Line2D([0], [0], color=goal_color, marker='*', linestyle='None', markersize=20, label='Goal')
            
            ax.add_artist(robot)
            ax.add_artist(goal)
            
            # --- CAMBIO 1: LEYENDA EN LA ESQUINA SUPERIOR DERECHA ---
            plt.legend([robot_legend, goal_legend], ['Robot', 'Goal'], fontsize=12, numpoints=1, loc='upper right')

            # --- HUMANOS ---
            # ... (Código de humanos se mantiene igual) ...
            human_positions = [[state[1][j].position for j in range(len(self.humans))] for state in self.states]
            humans = [plt.Circle(human_positions[0][i], self.humans[i].radius, fill=False) for i in range(len(self.humans))]
            human_numbers = [plt.text(humans[i].center[0] - x_offset, humans[i].center[1] - y_offset, str(i),
                                      color='green', fontsize=12) for i in range(len(self.humans))]
            for i, human_n in enumerate(human_numbers):
                ax.add_artist(humans[i])
                ax.add_artist(human_n)

            # --- CAMBIO 2: TEXTOS ORDENADOS EN ESQUINA SUPERIOR IZQUIERDA ---
            # Coordenadas: x=-19 (pegado a la izquierda), y=19 hacia abajo
            
            # Time
            time = plt.text(-19, 17, 'Time: {}'.format(0), fontsize=14, ha='left') 
            ax.add_artist(time)

            # Dist wp
            dist_wp = plt.text(-19, 15.5, 'Dist wp: {}'.format(round(self.dist_orient_wp[0][1], 2)), fontsize=14, ha='left')
            ax.add_artist(dist_wp)

            # X
            dist_x_wp = plt.text(-19, 14, 'x: {}'.format(round(self.xs[0], 2)), fontsize=14, ha='left')
            ax.add_artist(dist_x_wp)

            # Y
            dist_y_wp = plt.text(-19, 12.5, 'y: {}'.format(round(self.ys[0], 2)), fontsize=14, ha='left')
            ax.add_artist(dist_y_wp)

            # --- FLECHAS DE ORIENTACIÓN ---
            radius = self.robot.radius
            if self.robot.kinematics == 'unicycle':
                orientation = [((state[0].px, state[0].py), (state[0].px + radius * np.cos(state[0].theta),
                                                             state[0].py + radius * np.sin(state[0].theta))) for state
                               in self.states]
                orientations = [orientation]
            else:
                orientations = []
                for i in range(self.human_num + 1):
                    orientation = []
                    for state in self.states:
                        if i == 0:
                            agent_state = state[0]
                        else:
                            agent_state = state[1][i - 1]
                        theta = np.arctan2(agent_state.vy, agent_state.vx)
                        orientation.append(((agent_state.px, agent_state.py), (agent_state.px + radius * np.cos(theta),
                                             agent_state.py + radius * np.sin(theta))))
                    orientations.append(orientation)
            
            arrows = {}
            arrows[0] = [patches.FancyArrowPatch(*orientation[0], color=arrow_color, arrowstyle=arrow_style)
                      for orientation in orientations]
            
            arrows['rob_wp'] = [patches.FancyArrowPatch(*self.rob_wp_vectors[0], color=arrow_rob_wp, arrowstyle=arrow_style, linewidth=2)]
            
            for arrow in arrows[0]:
                ax.add_artist(arrow)

            for arr_wp in arrows['rob_wp']:
                ax.add_artist(arr_wp)

            global_step = {}
            global_step[0] = 0
            
            # --- FUNCIÓN DE ACTUALIZACIÓN (ANIMACIÓN) ---
            def update(frame_num):
                global_step[0] = frame_num
                robot.center = robot_positions[frame_num]
                
                for i, human in enumerate(humans):
                    human.center = human_positions[frame_num][i]
                    human_numbers[i].set_position((human.center[0] - x_offset, human.center[1] - y_offset))
                    
                    # Update robot-waypoint vector
                    for arr_wp in arrows['rob_wp']:
                        arr_wp.remove()
                    
                    arrows['rob_wp'] = [patches.FancyArrowPatch(*self.rob_wp_vectors[frame_num], color=arrow_rob_wp, arrowstyle=arrow_style, linewidth=2)]

                    for arr in arrows['rob_wp']:
                        ax.add_artist(arr)

                    # Update orientation arrows
                    for arrow in arrows[0]:
                        arrow.remove()
                    
                    arrows[0] = [patches.FancyArrowPatch(*orientation[frame_num], color=arrow_color,
                                                      arrowstyle=arrow_style) for orientation in orientations]
                    for arrow in arrows[0]:
                        ax.add_artist(arrow)
                    
                    if self.attention_weights is not None:
                        human.set_color(str(self.attention_weights[frame_num][i]))
            
                human_traj_update = [mlines.Line2D([(human_positions[frame_num][i])[0]], [(human_positions[frame_num][i])[1]], color=cmap(i), marker='.', linestyle='None', markersize=4) for i in range(len(self.humans))]
                robot_traj_update = [mlines.Line2D([robot.center[0]], [robot.center[1]], color='C4', marker='.', linestyle='None', markersize=4)] 
                
                for trajec in human_traj_update:
                    ax.add_artist(trajec)
                for r_trajec in robot_traj_update: 
                    ax.add_artist(r_trajec)
                
                time.set_text('Time: {:.2f}'.format(frame_num * self.time_step))
                dist_wp.set_text('Dist wp: {}'.format(round(self.dist_orient_wp[frame_num][1], 2)))
                dist_x_wp.set_text('x: {}'.format(round(self.xs[frame_num], 2)))
                dist_y_wp.set_text('y: {}'.format(round(self.ys[frame_num], 2)))

                # Draw all way points (Static)
                if self.all_w_points:
                    w_p_draw = [mlines.Line2D([value[0]], [value[1]], color='cyan', marker='.', linestyle='None', markersize=7) for value in self.all_w_points]
                    for wpd in w_p_draw:
                        ax.add_artist(wpd)
                
                # Draw dynamic way points
                if self.gif_w_points and len(self.gif_w_points) > frame_num:
                    frame_w_points = self.gif_w_points[frame_num]
                    w_p_draw = [mlines.Line2D([value[0]], [value[1]], color='black', marker='.', linestyle='None', markersize=7) for value in frame_w_points] 
                    for wpd in w_p_draw:
                        ax.add_artist(wpd)

            def plot_value_heatmap():
                assert self.robot.kinematics == 'holonomic', self.robot.kinematics
                fig, axis = plt.subplots()
                speeds = self.robot.policy.speeds
                rotations = self.robot.policy.rotations + [np.pi * 2]
                r, th = np.meshgrid(speeds, rotations)
                z = np.array(self.action_values[global_step[0] % len(self.states)][1:])
                z = (z - np.min(z)) / (np.max(z) - np.min(z))
                z = np.append(z, z[:6])
                z = z.reshape(16, 6)
                polar = plt.subplot(projection="polar")
                polar.tick_params(labelsize=16)
                mesh = plt.pcolormesh(th, r, z, cmap=plt.cm.viridis)
                plt.plot(rotations, r, color='k', ls='none')
                plt.grid()
                cbaxes = fig.add_axes([0.85, 0.1, 0.03, 0.8])
                cbar = plt.colorbar(mesh, cax=cbaxes)
                cbar.ax.tick_params(labelsize=16)
                plt.show()

            def on_click(event):
                anim.running ^= True
                if anim.running:
                    anim.event_source.stop()
                    if hasattr(self.robot.policy, 'action_values'):
                        plot_value_heatmap()
                else:
                    anim.event_source.start()

            fig.canvas.mpl_connect('key_press_event', on_click)
            anim = animation.FuncAnimation(fig, update, frames=len(self.states), interval=self.time_step * 1000)
            anim.running = True

            if output_file is not None:
                if self.test_sim == 'no':
                    scenario_type = 'no'
                elif self.test_sim == 'circle_crossing':
                    scenario_type = 'dyn'
                else:
                    scenario_type = 'stat'
                    
                output_file = os.path.join(output_file, f'{model_name}_{epsilon_dec}_{scenario_type}_{test_case}.gif')
                
                if os.path.exists(output_file):
                    base, ext = os.path.splitext(output_file)
                    output_file = f"{base}_copy{ext}"
                
                anim.save(output_file, writer='ffmpeg')
            else:
                anim.save('testcase_animation.gif', writer='ffmpeg')
                plt.show()
