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
  * AStarWeightedDefensiveAgent  -> es queda al seu camp, segueix els
                                    enemics que no veu (sonar) i els intercepta.

Totes dues classes hereten d'AStarWeightedBaseAgent, que conté les eines
compartides: la frontera de casa, els callejons sense sortida, el mapa de
risc, el seguiment d'enemics invisibles i la pròpia cerca A*.

Historial de versions
---------------------
  1.0  A* amb mapa de risc + aprofitar la càpsula per portar més menjar.
  2.0  + Defensor amb seguiment d'enemics invisibles (filtre sobre el sonar)
         que intercepta a la frontera en lloc de patrullar a cegues.
       + Anti-bucles a l'atacant (si va amunt i avall, busca una altra ruta).
"""

import random
from collections import deque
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

        # --- Seguiment d'enemics que no veiem (vegeu update_beliefs) ---
        self.mid_x = mid_x
        self.open_cells = [
            (x, y) for x in range(self.width) for y in range(self.height)
            if not self.walls[x][y]
        ]
        # beliefs[e] = {casella: probabilitat} per a cada enemic e. A l'inici
        # sabem segur que cada enemic és a la seva casella de sortida.
        self.beliefs = {
            e: {game_state.get_initial_agent_position(e): 1.0}
            for e in self.get_opponents(game_state)
        }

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

    ###########################################
    # Seguiment d'enemics invisibles (beliefs) #
    ###########################################

    # Radi de visió del joc (distància Manhattan) i soroll màxim del sonar.
    SIGHT_RANGE = 5
    SONAR_NOISE = 6

    def is_home_side(self, pos):
        """True si la casella és al nostre camp."""
        return pos[0] < self.mid_x if self.red else pos[0] >= self.mid_x

    def update_beliefs(self, game_state, eaten_cells=()):
        """
        Actualitza on creiem que és cada enemic, fent servir NOMÉS informació
        que el joc ens dona legalment a cada torn:

          - Si el veiem, sabem la seva posició exacta.
          - Si no el veiem, tenim una distància amb soroll (Manhattan ± 6)
            des de la nostra posició (game_state.get_agent_distances()).
          - Sabem si és Pacman (al nostre camp) o fantasma (al seu camp).
          - Si no el veiem, és a més de 5 caselles dels dos agents nostres.
          - Si ens han menjat una bola, el Pacman enemic és en aquella casella.

        És un filtre bayesià senzill sobre les caselles del mapa:
          1. Pas de temps: cada casella reparteix la seva probabilitat entre
             ella mateixa i els veïns lliures (l'enemic s'ha mogut un pas).
          2. Observació: s'eliminen les caselles incompatibles amb tot l'anterior.
          3. Si no en queda cap (p. ex. l'enemic ha mort i ha reaparegut),
             tornem a començar: la seva sortida si és compatible, i si no,
             totes les caselles compatibles amb la mateixa probabilitat.
        """
        my_pos = game_state.get_agent_position(self.index)
        team_pos = [game_state.get_agent_position(i) for i in self.get_team(game_state)]
        noisy = game_state.get_agent_distances()

        for e in self.get_opponents(game_state):
            state = game_state.get_agent_state(e)
            pos = state.get_position()
            if pos is not None:
                self.beliefs[e] = {nearest_point(pos): 1.0}
                continue

            def compatible(c):
                # Camp correcte segons si és Pacman o fantasma.
                if self.is_home_side(c) != state.is_pacman:
                    return False
                # Si no el veiem, no pot ser a prop de cap dels nostres agents.
                if any(util.manhattan_distance(c, t) <= self.SIGHT_RANGE for t in team_pos):
                    return False
                # Ha de quadrar amb la lectura del sonar.
                if noisy is not None and abs(util.manhattan_distance(c, my_pos) - noisy[e]) > self.SONAR_NOISE:
                    return False
                return True

            # 1. Pas de temps.
            new = {}
            for (x, y), p in self.beliefs[e].items():
                moves = [(x, y)] + [
                    (x + dx, y + dy) for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]
                    if not self.walls[x + dx][y + dy]
                ]
                share = p / len(moves)
                for m in moves:
                    new[m] = new.get(m, 0.0) + share

            # 2. Observació.
            new = {c: p for c, p in new.items() if compatible(c)}

            # 3. Hem perdut la pista: reiniciem.
            if not new:
                start = game_state.get_initial_agent_position(e)
                if compatible(start):
                    new = {start: 1.0}
                else:
                    new = {c: 1.0 for c in self.open_cells if compatible(c)} or {start: 1.0}

            total = sum(new.values())
            self.beliefs[e] = {c: p / total for c, p in new.items()}

        # Una bola menjada delata el Pacman enemic. Només ho fem servir si hi
        # ha un únic Pacman enemic invisible (si n'hi ha dos no sabem quin és).
        if eaten_cells:
            hidden_pacmen = [
                e for e in self.get_opponents(game_state)
                if game_state.get_agent_state(e).is_pacman
                and game_state.get_agent_position(e) is None
            ]
            if len(hidden_pacmen) == 1:
                self.beliefs[hidden_pacmen[0]] = {next(iter(eaten_cells)): 1.0}

    def most_likely_position(self, enemy):
        """Casella amb més probabilitat de ser on és l'enemic."""
        belief = self.beliefs[enemy]
        return max(belief, key=belief.get)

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

    A més:
      0. (Desactivat) Si som al nostre camp i hi ha un invasor visible a
         prop, ens el mengem abans de sortir a atacar (HELP_DEFEND).
      - Si detectem que estem encallats anant amunt i avall, encarim les
        caselles per on acabem de passar perquè A* busqui una altra ruta
        (ANTI_LOOP).

    El primer objectiu per al qual A* troba camí és el que s'executa.
    """

    # Desactivat: a les proves (20 partides) feia perdre punts, perquè
    # l'atacant es distreia en lloc de sortir a atacar.
    HELP_DEFEND = False
    HELP_DEFEND_RADIUS = 5
    ANTI_LOOP = True
    LOOP_WINDOW = 12      # quants torns recordem
    LOOP_MAX_CELLS = 4    # si en aquests torns hem trepitjat <= 4 caselles, estem encallats
    LOOP_PENALTY = 25     # cost extra per a les caselles recents quan estem encallats

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        # Últimes posicions de l'atacant, per detectar bucles.
        self.recent_positions = deque(maxlen=self.LOOP_WINDOW)

    def choose_action(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()

        # Prioritat 0: ajudar a defensar. Només si som fantasma (al nostre camp),
        # no estem espantats i l'invasor és molt a prop: és gairebé gratis i
        # el fa tornar a la seva sortida.
        if self.HELP_DEFEND and not my_state.is_pacman and my_state.scared_timer == 0:
            near_invaders = []
            for i in self.get_opponents(game_state):
                enemy = game_state.get_agent_state(i)
                pos = enemy.get_position()
                if enemy.is_pacman and pos is not None and \
                        self.get_maze_distance(my_pos, pos) <= self.HELP_DEFEND_RADIUS:
                    near_invaders.append(nearest_point(pos))
            if near_invaders:
                action = self.a_star_search(my_pos, near_invaders)
                if action is not None:
                    return action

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

        # --- Detecció de bucles ---
        # Si en els últims LOOP_WINDOW torns només hem passat per unes poques
        # caselles, probablement un fantasma ens bloqueja i A* ens fa anar
        # amunt i avall. Encarint aquestes caselles, A* tria una altra ruta.
        self.recent_positions.append(nearest_point(my_pos))
        if self.ANTI_LOOP and len(self.recent_positions) == self.LOOP_WINDOW and \
                len(set(self.recent_positions)) <= self.LOOP_MAX_CELLS:
            for cell in set(self.recent_positions):
                risk_map[cell] = risk_map.get(cell, 0) + self.LOOP_PENALTY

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
      2. Si hi ha un invasor que no veu: anar a la posició on és més probable
         que sigui (segons update_beliefs).
      3. Si no hi ha invasors: esperar al punt de la frontera més proper a
         l'enemic que tenim més a prop d'entrar, per interceptar-lo.

    Amb USE_TRACKING = False es fa servir el comportament antic: anar on han
    menjat l'última bola i, si no, patrullar entre dos punts de la frontera.
    """

    USE_TRACKING = True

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

        if self.USE_TRACKING:
            self.update_beliefs(game_state, eaten)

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

        if self.USE_TRACKING:
            opponents = self.get_opponents(game_state)
            hidden_invaders = [
                e for e in opponents
                if game_state.get_agent_state(e).is_pacman
                and game_state.get_agent_position(e) is None
            ]
            # --- Prioritat 2: invasor que no veiem -> on és més probable ---
            # (Si estem espantats no el busquem: anem a vigilar la frontera.)
            if hidden_invaders and my_state.scared_timer == 0:
                targets = [self.most_likely_position(e) for e in hidden_invaders]
                targets = [t for t in targets if t not in enemy_side]
                action = self.a_star_search(my_pos, targets, avoid_positions=enemy_side)
                if action is not None:
                    return action

            # --- Prioritat 3: interceptar a la frontera ---
            # Esperem al punt de la frontera més proper a l'enemic que creiem
            # més a prop d'entrar al nostre camp.
            threats = [self.most_likely_position(e) for e in opponents]
            guard = min(
                self.home_border,
                key=lambda b: min(self.get_maze_distance(b, t) for t in threats)
            )
            action = self.a_star_search(my_pos, [guard], avoid_positions=enemy_side)
            if action is not None:
                return action

        # --- Prioritat 2 (sense seguiment): sabem on han menjat ---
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
