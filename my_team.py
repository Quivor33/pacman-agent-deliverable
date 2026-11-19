# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

"""
Equip de dos agents basats en cerca A* amb costos ponderats.

Idea general
------------
Cap dels dos agents fa servir aprenentatge ni funcions d'avaluació lineals:
a cada torn decideixen un OBJECTIU (menjar, càpsula, frontera, invasor...)
amb unes regles simples i després calculen el camí cap a aquest objectiu amb
A*. El "truc" és que A* no busca el camí més curt sinó el més BARAT: cada
casella té un cost extra (risc) segons com de perillosa és, de manera que el
camí resultant esquiva fantasmes i callejons sense sortida de forma natural.

  * AStarWeightedOffensiveAgent  -> entra al camp rival, menja i torna a casa.
  * AStarWeightedDefensiveAgent  -> es queda al seu camp, persegueix invasors
                                    i patrulla la frontera.

Totes dues classes hereten d'AStarWeightedBaseAgent, que conté les eines
compartides: la frontera de casa, els callejons sense sortida, el mapa de
risc i la pròpia cerca A*.
"""

import random
import contest.util as util

from contest.capture_agents import CaptureAgent
from contest.game import Directions, Actions
from contest.util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='AStarWeightedOffensiveAgent', second='AStarWeightedDefensiveAgent', num_training=0):
    """
    Crea l'equip: un agent ofensiu (first) i un de defensiu (second).

    El framework crida aquesta funció amb els índexs dels dos agents.
    Els noms de les classes es poden canviar des de la línia d'ordres amb
    --redOpts / --blueOpts (p. ex. first=AStarWeightedDefensiveAgent), però al
    concurs es fan servir els valors per defecte, així que aquests han de ser
    sempre la configuració bona.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##############
# Agents, A* #
##############

class AStarWeightedBaseAgent(CaptureAgent):
    """
    Classe base amb tot el que comparteixen els dos agents:
      - informació estàtica del mapa (murs, mida, frontera, callejons),
      - detecció de fantasmes perillosos,
      - mapa de risc (cost extra per casella),
      - cerca A* ponderada que retorna directament la PRIMERA acció del camí.
    """

    def register_initial_state(self, game_state):
        """
        S'executa un sol cop a l'inici de la partida (hi ha ~15 s de marge).
        Aquí es precalcula tot el que no canvia durant el joc, per no haver-ho
        de recalcular a cada torn (on només hi ha ~1 s per decidir).
        """
        # La crida al pare inicialitza, entre d'altres, el càlcul de distàncies
        # de laberint (get_maze_distance), que fem servir com a heurística.
        super().register_initial_state(game_state)
        self.start = game_state.get_agent_position(self.index)
        self.walls = game_state.get_walls()
        self.width = self.walls.width
        self.height = self.walls.height

        # Frontera de casa: la columna del NOSTRE costat que toca la línia del
        # mig. Arribar a qualsevol d'aquestes caselles vol dir que som a casa
        # (i, per tant, que dipositem el menjar que portem). L'equip vermell
        # juga a l'esquerra (columna mid_x - 1) i el blau a la dreta (mid_x).
        mid_x = self.width // 2
        border_x = mid_x - 1 if self.red else mid_x
        self.home_border = [
            (border_x, y) for y in range(1, self.height - 1)
            if not self.walls[border_x][y]
        ]

        # Callejons sense sortida precalculats (es fan servir per penalitzar-los
        # quan hi ha un fantasma a prop).
        self.dead_ends = self._compute_dead_ends()

    def _compute_dead_ends(self):
        """
        Retorna el conjunt de caselles que pertanyen a un callejó sense sortida.

        Algorisme de "pelar" el laberint:
          1. Una casella lliure amb <= 1 veí lliure és el fons d'un callejó.
          2. La marquem i la tractem com si fos un mur.
          3. Repetim fins que no canviï res: així la casella anterior del
             passadís passa a tenir també 1 sol veí i es marca, i el callejó
             es va "pelant" des del fons fins a la cruïlla d'entrada.

        Resultat: totes les caselles d'on només es pot sortir desfent el camí
        (on un fantasma ens pot atrapar). Les zones amb bucles no es marquen.
        """
        dead_ends = set()
        changed = True
        while changed:
            changed = False
            # Les vores del mapa sempre són murs, per això recorrem de 1 a N-2.
            for x in range(1, self.width - 1):
                for y in range(1, self.height - 1):
                    if self.walls[x][y] or (x, y) in dead_ends:
                        continue
                    # Comptem quants veïns són transitables i encara NO estan
                    # marcats com a callejó.
                    open_neighbors = 0
                    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        nx, ny = x + dx, y + dy
                        if not self.walls[nx][ny] and (nx, ny) not in dead_ends:
                            open_neighbors += 1
                    if open_neighbors <= 1:
                        dead_ends.add((x, y))
                        changed = True
        return dead_ends

    def get_active_ghosts(self, game_state):
        """
        Retorna els fantasmes enemics que són PERILLOSOS ara mateix:
          - no són Pacman (és a dir, estan defensant el seu camp),
          - són visibles (get_position() no és None; si estan lluny no els veiem),
          - no estan espantats, o els queden <= 2 torns d'espant (marge de
            seguretat: un fantasma a punt de "despertar-se" ja es considera perill).
        """
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        return [
            e for e in enemies
            if not e.is_pacman and e.get_position() is not None and e.scared_timer <= 2
        ]

    def get_risk_map(self, game_state, avoid_dead_ends=False):
        """
        Construeix un diccionari {casella: cost_extra} que A* suma al cost de
        cada pas. No prohibeix caselles, només les fa més "cares", així que
        A* encara hi pot passar si no hi ha cap alternativa raonable.

        Costos:
          - Callejons sense sortida: +80 (només si avoid_dead_ends=True).
          - Al voltant de cada fantasma actiu, segons distància Manhattan:
                0 -> +1000  (la casella del fantasma: pràcticament prohibida)
                1 -> +500
                2 -> +60
                3 -> +15
            Si dues fonts de risc coincideixen es queda el valor màxim.

        Nota: la distància és Manhattan (en línia recta), no de laberint, així
        que també penalitza caselles a l'altra banda d'un mur.
        """
        risk = {}
        if avoid_dead_ends:
            for pos in self.dead_ends:
                risk[pos] = 80

        for ghost in self.get_active_ghosts(game_state):
            gx, gy = nearest_point(ghost.get_position())
            gx, gy = int(gx), int(gy)
            # Recorrem el quadrat 7x7 al voltant del fantasma i ens quedem amb
            # les caselles a distància Manhattan <= 3 (un rombe).
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    dist = abs(dx) + abs(dy)
                    if dist == 0:
                        risk[(gx + dx, gy + dy)] = 1000
                    elif dist == 1:
                        risk[(gx + dx, gy + dy)] = max(risk.get((gx + dx, gy + dy), 0), 500)
                    elif dist == 2:
                        risk[(gx + dx, gy + dy)] = max(risk.get((gx + dx, gy + dy), 0), 60)
                    elif dist == 3:
                        risk[(gx + dx, gy + dy)] = max(risk.get((gx + dx, gy + dy), 0), 15)
        return risk

    def a_star_search(self, start_pos, goals, risk_map=None, avoid_positions=None):
        """
        Cerca A* des de start_pos fins a QUALSEVOL casella de `goals`.

        Paràmetres:
          - goals: llista de caselles objectiu (n'hi ha prou d'arribar a una).
          - risk_map: costos extra per casella (vegeu get_risk_map).
          - avoid_positions: caselles PROHIBIDES (A* no hi entra mai).

        Cost d'un pas = 1 + risk_map[casella_destí].
        Heurística = distància de laberint a l'objectiu més proper. És
        admissible perquè el risc mai és negatiu (el cost real >= distància).

        Retorna:
          - la PRIMERA acció del camí òptim (només ens cal saber cap on moure'ns
            aquest torn; el torn següent es torna a planificar amb l'estat nou),
          - Directions.STOP si ja som sobre un objectiu,
          - None si no hi ha cap camí possible.
        """
        if not goals:
            return None

        # Les posicions poden venir com a floats; les passem a enters de graella.
        start = (int(nearest_point(start_pos)[0]), int(nearest_point(start_pos)[1]))
        goal_set = set(goals)
        if start in goal_set:
            return Directions.STOP

        risk = risk_map if risk_map is not None else {}
        avoid = avoid_positions if avoid_positions is not None else set()

        def heuristic(pos):
            # Distància real de laberint (precalculada pel framework) a
            # l'objectiu més proper.
            return min(self.get_maze_distance(pos, g) for g in goal_set)

        # Cada element de la frontera és (posició, camí_fins_aquí, cost_acumulat)
        # i la prioritat és f = g + h.
        frontier = util.PriorityQueue()
        frontier.push((start, [], 0), heuristic(start))
        # visited[pos] = millor cost amb què hem expandit pos. Permet tornar a
        # expandir una casella si hi arribem per un camí més barat.
        visited = {}

        while not frontier.is_empty():
            current_pos, path, current_cost = frontier.pop()

            # Si ja l'havíem expandit amb un cost igual o millor, la saltem.
            if current_pos in visited and visited[current_pos] <= current_cost:
                continue
            visited[current_pos] = current_cost

            if current_pos in goal_set:
                return path[0] if path else Directions.STOP

            # Generem els 4 successors (no considerem STOP dins la cerca).
            x, y = current_pos
            for action in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
                dx, dy = Actions.direction_to_vector(action)
                next_pos = (int(x + dx), int(y + dy))

                if 0 <= next_pos[0] < self.width and 0 <= next_pos[1] < self.height:
                    if not self.walls[next_pos[0]][next_pos[1]] and next_pos not in avoid:
                        step_cost = 1 + risk.get(next_pos, 0)
                        new_cost = current_cost + step_cost
                        if next_pos not in visited or new_cost < visited[next_pos]:
                            priority = new_cost + heuristic(next_pos)
                            frontier.push((next_pos, path + [action], new_cost), priority)

        # S'ha buidat la frontera sense trobar cap objectiu: no hi ha camí.
        return None


###################
# Offensive Agent #
###################

class AStarWeightedOffensiveAgent(AStarWeightedBaseAgent):
    """
    Agent atacant. A cada torn tria un objectiu per ordre de prioritat:

      1. Càpsula, si hi ha un fantasma perillós a <= 6 passos.
      2. Tornar a la frontera de casa, si convé assegurar els punts.
         Mentre la càpsula està activa no hi ha límit de boles (vegeu
         power_active).
      3. Menjar més proper (en cost), evitant callejons si hi ha perill.
      4. Tornar a casa si no s'ha trobat cap camí al menjar.
      5. Acció legal aleatòria com a últim recurs.

    El primer objectiu per al qual A* troba camí és el que s'executa.
    """

    def choose_action(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        food_list = self.get_food(game_state).as_list()
        capsules = self.get_capsules(game_state)
        active_ghosts = self.get_active_ghosts(game_state)

        # Distància de laberint al fantasma perillós més proper
        # (999 = cap fantasma perillós a la vista).
        min_ghost_dist = min([self.get_maze_distance(my_pos, g.get_position()) for g in active_ghosts], default=999)

        # Només penalitzem els callejons quan hi ha un fantasma a prop;
        # si no, menjar dins un callejó és segur i no cal fer voltes.
        avoid_dead_ends = (min_ghost_dist <= 6)
        risk_map = self.get_risk_map(game_state, avoid_dead_ends=avoid_dead_ends)

        # --- Decidir si cal tornar a casa a dipositar el menjar ---
        carrying = my_state.num_carrying
        # timeleft compta els moviments dels 4 agents; dividint per 4 obtenim
        # aproximadament quants moviments ens queden a nosaltres.
        time_left = game_state.data.timeleft // 4
        dist_home = min(self.get_maze_distance(my_pos, h) for h in self.home_border)

        # --- Càpsula activa ---
        # El joc amaga la posició dels enemics llunyans, però NO el seu
        # scared_timer, així que sempre sabem quants torns d'espant queden.
        # Prenem el mínim dels dos enemics: si algun ja no està espantat (p. ex.
        # perquè ha estat menjat i ha reaparegut), la càpsula no ens protegeix.
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        power_left = min(e.scared_timer for e in enemies)
        # La càpsula ens "cobreix" mentre l'espant duri més del que trigaríem a
        # tornar a casa, amb 5 moviments de marge. Durant aquest temps no cal
        # tornar per haver arribat al límit de boles.
        power_active = power_left > dist_home + 5

        should_return_home = (
            # Només en queden 2: ja no cal menjar més per guanyar (cal deixar-ne 2).
            len(food_list) <= 2 or
            # Ja en portem prou: assegurem els punts abans d'arriscar-los
            # (excepte si la càpsula encara ens protegeix).
            (carrying >= 6 and not power_active) or
            # En portem uns quants i un fantasma ens persegueix de prop.
            (carrying >= 3 and min_ghost_dist <= 4) or
            # S'acaba la partida: tornem amb marge de 6 moviments.
            (carrying > 0 and time_left <= dist_home + 6)
        )

        # Prioritat 1: amb un fantasma a prop, una càpsula ens salva (l'espanta
        # i el podem ignorar). El mapa de risc fa que el camí l'esquivi.
        if min_ghost_dist <= 6 and capsules:
            action = self.a_star_search(my_pos, capsules, risk_map=risk_map)
            if action is not None:
                return action

        # Prioritat 2: tornar a casa (qualsevol casella de la frontera serveix).
        if should_return_home:
            action = self.a_star_search(my_pos, self.home_border, risk_map=risk_map)
            if action is not None:
                return action

        # Prioritat 3: anar a menjar. Amb perill a prop, descartem el menjar
        # que hi ha dins de callejons; si tot el que queda és dins de
        # callejons, fem servir la llista completa igualment.
        safe_food = [f for f in food_list if f not in self.dead_ends] if avoid_dead_ends else food_list
        targets = safe_food if safe_food else food_list

        if targets:
            # Passem TOTES les boles com a objectius: A* arriba a la que té
            # menor cost (distància + risc), no necessàriament la més propera.
            action = self.a_star_search(my_pos, targets, risk_map=risk_map)
            if action is not None:
                return action

        # Prioritat 4: no hi ha menjar assolible -> tornem a casa.
        action = self.a_star_search(my_pos, self.home_border, risk_map=risk_map)
        if action is not None:
            return action

        # Prioritat 5: cap camí trobat (no hauria de passar gairebé mai).
        legal = game_state.get_legal_actions(self.index)
        return random.choice(legal)


###################
# Defensive Agent #
###################

class AStarWeightedDefensiveAgent(AStarWeightedBaseAgent):
    """
    Agent defensor. No surt MAI del seu camp (totes les cerques prohibeixen el
    costat enemic). Prioritats a cada torn:

      1. Si veu invasors: perseguir-los (o mantenir distància si està espantat).
      2. Si no en veu però li han menjat una bola: anar on ha passat.
      3. Si no hi ha cap alerta: patrullar entre dos punts de la frontera.
    """

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        # Menjar que defensem al torn anterior; comparant-lo amb l'actual
        # sabrem si un invasor (encara que no el veiem) s'ha menjat alguna bola.
        self.prev_food = self.get_food_you_are_defending(game_state).as_list()
        # Última posició coneguda on un invasor invisible ha menjat.
        self.last_eaten_food = None
        # Índex (0 o 1) del punt de patrulla cap on anem.
        self.patrol_index = 0

    def choose_action(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()

        # --- Detectar boles menjades des del torn anterior ---
        # Serveix per localitzar invasors que són fora del nostre radi de visió.
        current_food = self.get_food_you_are_defending(game_state).as_list()
        eaten = set(self.prev_food) - set(current_food)
        if eaten:
            self.last_eaten_food = list(eaten)[0]
        self.prev_food = current_food

        # Invasors = enemics que són Pacman (al nostre camp) i que veiem.
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        invaders = [e for e in enemies if e.is_pacman and e.get_position() is not None]

        # Totes les caselles del camp enemic. Es passen a A* com a prohibides
        # perquè el defensor no creui mai la línia (si ho fes, es convertiria
        # en Pacman i deixaria de poder menjar-se invasors).
        enemy_side = set()
        mid_x = self.width // 2
        for x in range(self.width):
            is_enemy_x = (x >= mid_x) if self.red else (x < mid_x)
            if is_enemy_x:
                for y in range(self.height):
                    enemy_side.add((x, y))

        # --- Prioritat 1: hi ha invasors visibles ---
        if invaders:
            # Ja sabem on són exactament; la pista de la bola menjada sobra.
            self.last_eaten_food = None
            invader_positions = [
                (int(nearest_point(inv.get_position())[0]), int(nearest_point(inv.get_position())[1]))
                for inv in invaders
            ]

            if my_state.scared_timer > 0:
                # Estem espantats (l'enemic ha menjat una càpsula): si el toquem,
                # ens mengen ELLS. Marquem com a zona prohibida un quadrat 5x5
                # al voltant de cada invasor i ens retirem cap a una casella de
                # la frontera fora d'aquesta zona, per estar a punt quan
                # s'acabi l'espant.
                danger = set()
                for ix, iy in invader_positions:
                    for dx in range(-2, 3):
                        for dy in range(-2, 3):
                            danger.add((ix + dx, iy + dy))
                safe_border = [p for p in self.home_border if p not in danger] or self.home_border
                action = self.a_star_search(my_pos, safe_border, avoid_positions=enemy_side | danger)
            else:
                # Situació normal: anar directes a l'invasor més proper.
                action = self.a_star_search(my_pos, invader_positions, avoid_positions=enemy_side)

            if action is not None:
                return action

        # --- Prioritat 2: no veiem ningú però sabem on han menjat ---
        if self.last_eaten_food is not None:
            if nearest_point(my_pos) == self.last_eaten_food:
                # Ja hi hem arribat i no hi ha ningú: oblidem la pista.
                self.last_eaten_food = None
            else:
                action = self.a_star_search(my_pos, [self.last_eaten_food], avoid_positions=enemy_side)
                if action is not None:
                    return action

        # --- Prioritat 3: patrulla ---
        # Anem i tornem entre dues caselles de la frontera, al 25% i al 75% de
        # la llista (ordenada per y), per cobrir la part de dalt i la de baix.
        patrol_points = [
            self.home_border[len(self.home_border) // 4],
            self.home_border[(3 * len(self.home_border)) // 4]
        ]
        target = patrol_points[self.patrol_index]
        if nearest_point(my_pos) == target:
            # Hem arribat a un extrem: canviem cap a l'altre.
            self.patrol_index = 1 - self.patrol_index
            target = patrol_points[self.patrol_index]

        action = self.a_star_search(my_pos, [target], avoid_positions=enemy_side)
        if action is not None:
            return action

        # Últim recurs si no s'ha trobat cap camí.
        legal = game_state.get_legal_actions(self.index)
        return random.choice(legal)
