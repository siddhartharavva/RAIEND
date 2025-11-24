from controller import Supervisor
import math
import heapq

# ==========================================
# 1. CONFIGURATION
# ==========================================
robot = Supervisor()
TIME_STEP = int(robot.getBasicTimeStep())

# --- MANUAL MAP (Your House Layout) ---
# Based on the coordinates that generated the correct image.
# Format: (Center_X, Center_Y, Size_X, Size_Y)
# Note: We treat the second coordinate as Y to match your working movement code.
MANUAL_MAP = [
    (-8.14,  -35.0,   1.0,     30.0),   # WALL1
    (-31.1,  40.10,   1.0,     20.0),   # WALL2
    (8.5,    -31.3,    1.0,    38.0),   # WALL3
    (29.0,   5.32,    42.0,    1.0),    # WALL4 
    (-30.8,  -5.89,   38.0,    1.0),    # WALL5
    (-19.8,  16.3,    25.0,    1.0),    # WALL6
    (-11.8,  -5.77,   1.0,     5.0),    # WALL7
    (8.2,    4.24,    1.0,     10.0),   # WALL8
    (-9.1,   39.0,    1.0,     22.0),   # WALL9
    (8.2,    36.30,   1.0,     28.0),   # WALL10
]

# --- NAVIGATION SETTINGS ---
ARENA_SIZE = 100.0      
CELL_SIZE = 1.0         
ROBOT_RADIUS = 3
REACH_DIST = 1.6        
ROT_KP = 1.5            
ROTATE_THRESHOLD = 0.4  
STOP_ROTATE_THRESHOLD = 0.1
RAMP_STEP = 0.02        
COMPASS_OFFSET = 1.57   

# --- DEVICES ---
gps = robot.getDevice("gps")
gps.enable(TIME_STEP)
compass = robot.getDevice("compass")
compass.enable(TIME_STEP)

motor_names = [
    "RPC","RPF","RPT", "RMC","RMF","RMT", "RAC","RAF","RAT",
    "LPC","LPF","LPT", "LMC","LMF","LMT", "LAC","LAF","LAT"
]
motors = []
for name in motor_names:
    m = robot.getDevice(name)
    if m:
        m.setPosition(float('inf'))
        m.setVelocity(m.getMaxVelocity())
        motors.append(m)

# --- GAIT (From your working code) ---
FREQ = 0.5
A = [0.25, 0.2, -0.05, -0.25, -0.2, 0.05, 0.25, 0.2, -0.05,   
     0.25, -0.2, 0.05, -0.25, 0.2, -0.05, 0.25, -0.2, 0.05]   
P = [0.0, 2.0, 2.5] * 6
D = [-0.6, 0.8, -2.4, 0.0, 0.8, -2.4, 0.6, 0.8, -2.4,        
      0.6, 0.8, -2.4, 0.0, 0.8, -2.4, -0.6, 0.8, -2.4]       

# ==========================================
# 2. MATH & GRID UTILITIES
# ==========================================
# Center grid at (0,0)
ARENA_X0 = -ARENA_SIZE / 2
ARENA_Y0 = -ARENA_SIZE / 2
GRID_W = int(ARENA_SIZE / CELL_SIZE)
GRID_H = int(ARENA_SIZE / CELL_SIZE)

def normalize_angle(angle):
    while angle > math.pi: angle -= 2*math.pi
    while angle < -math.pi: angle += 2*math.pi
    return angle

def get_pose():
    v = gps.getValues()
    # USING X AND Y (Indices 0 and 1) AS REQUESTED
    x, y = v[0], v[1]
    
    c = compass.getValues()
    # USING X AND Y COMPASS AS REQUESTED
    heading_raw = -math.atan2(c[1], c[0]) 
    
    heading = normalize_angle(heading_raw + COMPASS_OFFSET)
    return x, y, heading

def world_to_grid(x, y):
    gx = int((x - ARENA_X0) / CELL_SIZE)
    gy = int((y - ARENA_Y0) / CELL_SIZE)
    return max(0, min(GRID_W-1, gx)), max(0, min(GRID_H-1, gy))

def grid_to_world(i, j):
    wx = ARENA_X0 + (i + 0.5) * CELL_SIZE
    wy = ARENA_Y0 + (j + 0.5) * CELL_SIZE
    return wx, wy

# ==========================================
# 3. MAP BUILDING
# ==========================================
def build_grid():
    print(f"\n{'='*30}")
    print(f">> BUILDING MANUAL MAP")
    grid = [[0]*GRID_H for _ in range(GRID_W)]
    padding = int(ROBOT_RADIUS / CELL_SIZE)
    
    count = 0
    for x, y, sx, sy in MANUAL_MAP:
        count += 1
        
        i_min, j_min = world_to_grid(x - sx/2, y - sy/2)
        i_max, j_max = world_to_grid(x + sx/2, y + sy/2)
        
        # Apply Padding
        i_min = max(0, i_min - padding)
        j_min = max(0, j_min - padding)
        i_max = min(GRID_W-1, i_max + padding)
        j_max = min(GRID_H-1, j_max + padding)
        
        for i in range(i_min, i_max+1):
            for j in range(j_min, j_max+1):
                grid[i][j] = 1
                
    print(f">> Added {count} manual obstacles.")
    return grid

# ==========================================
# 4. PATHFINDING (8-Way A*)
# ==========================================
def astar(grid, start, goal):
    print(f"[PLAN] Planning {start} -> {goal}")
    if grid[start[0]][start[1]] == 1:
        print("!! START INSIDE WALL !!")
        return []
    if grid[goal[0]][goal[1]] == 1:
        print("!! GOAL INSIDE WALL !!")
        return []

    pq = [(0, start)]
    came = {start:None}
    cost = {start:0}
    
    # 8 Directions (Diagonals cost 1.41)
    moves = [
        (0,1,1), (0,-1,1), (1,0,1), (-1,0,1), 
        (1,1,1.41), (-1,1,1.41), (1,-1,1.41), (-1,-1,1.41)
    ]
    
    while pq:
        _, cur = heapq.heappop(pq)
        if cur == goal: break
        
        for dx, dy, w in moves:
            nx, ny = cur[0]+dx, cur[1]+dy
            if 0<=nx<GRID_W and 0<=ny<GRID_H and grid[nx][ny]==0:
                nc = cost[cur] + w
                if (nx,ny) not in cost or nc < cost[(nx,ny)]:
                    cost[(nx,ny)] = nc
                    h = math.hypot(goal[0]-nx, goal[1]-ny)
                    heapq.heappush(pq, (nc+h, (nx,ny)))
                    came[(nx,ny)] = cur
                    
    if goal not in came: return []
    
    path = []
    n = goal
    while n:
        path.append(n)
        n = came[n]
    path.reverse()
    
    # Smoothing (String Pulling)
    if len(path) > 2:
        smooth = [path[0]]
        for i in range(1, len(path)-1):
            p, c, n = smooth[-1], path[i], path[i+1]
            # Keep only points where direction changes
            if not (c[0]-p[0] == n[0]-c[0] and c[1]-p[1] == n[1]-c[1]):
                smooth.append(c)
        smooth.append(path[-1])
        return smooth
        
    return path

# ==========================================
# 5. VISUALIZATION
# ==========================================
def print_ascii_map(grid, path_nodes=None, start=None, goal=None):
    print(f"\n{'='*60}")
    print(f"MAP ({GRID_W}x{GRID_H})")
    path_set = set(path_nodes) if path_nodes else set()

    # Flipped Y loop for visualization
    for y in range(GRID_H - 1, -1, -1):
        line = "" 
        for x in range(GRID_W):
            if (x, y) == start: line += "S"
            elif (x, y) == goal: line += "G"
            elif grid[x][y] == 1: line += "#" 
            elif (x, y) in path_set: line += "o" 
            else: line += "." 
        print(line)
    print(f"{'='*60}\n")

def clear_markers():
    for i in range(500):
        n = robot.getFromDef(f"WP{i}")
        if n: n.remove()

def spawn_marker(x, y, idx):
    s = (f'DEF WP{idx} Transform {{ translation {x} {y} 0.05 '
         f'children [ Shape {{ geometry Sphere {{ radius 0.5 }} '
         f'appearance PBRAppearance {{ baseColor 0 1 0 roughness 1 }} }} ] }}')
    robot.getRoot().getField("children").importMFNodeFromString(-1, s)

def remove_marker(idx):
    n = robot.getFromDef(f"WP{idx}")
    if n: n.remove()

# ==========================================
# 6. MAIN LOOP
# ==========================================
clear_markers()
robot.step(TIME_STEP)

# 1. Build Map
grid_map = build_grid()

# 2. Get Positions
rx, ry, _ = get_pose()
start_node = world_to_grid(rx, ry)

goal_node = robot.getFromDef("GOAL")
if goal_node:
    gp = goal_node.getField("translation").getSFVec3f()
    # Use 0 and 1 (X and Y)
    gx, gy = world_to_grid(gp[0], gp[1])
else:
    print("!! NO GOAL FOUND !!")
    gx, gy = start_node

# 3. Plan Path
path_nodes = astar(grid_map, start_node, (gx, gy))
print_ascii_map(grid_map, path_nodes, start_node, (gx, gy))

waypoints = [grid_to_world(i, j) for i, j in path_nodes]
print(f">> Path Steps: {len(waypoints)}")

for i, (wx, wy) in enumerate(waypoints):
    if i % 2 == 0 or i == len(waypoints)-1: 
        spawn_marker(wx, wy, i)

curr_wp = 0
state = "WALK"
curr_fwd, curr_turn = 0.0, 0.0
cnt = 0

while robot.step(TIME_STEP) != -1:
    cnt += 1
    now = robot.getTime()
    rx, ry, heading = get_pose()
    
    tgt_fwd, tgt_turn = 0.0, 0.0
    
    if curr_wp < len(waypoints):
        tx, ty = waypoints[curr_wp]
        dist = math.hypot(tx - rx, ty - ry)
        
        if dist < REACH_DIST:
            remove_marker(curr_wp)
            print(f"[NAV] Reached WP {curr_wp}")
            curr_wp += 1
            continue
            
        t_ang = math.atan2(ty - ry, tx - rx)
        err = normalize_angle(t_ang - heading)
        
        if state == "WALK" and abs(err) > ROTATE_THRESHOLD: state = "ROTATE"
        elif state == "ROTATE" and abs(err) < STOP_ROTATE_THRESHOLD: state = "WALK"
        
        if state == "ROTATE":
            tgt_turn = 1.0 if err > 0 else -1.0
        else:
            tgt_fwd = 1.0
            tgt_turn = max(-0.5, min(0.5, err * ROT_KP))
    else:
        if cnt % 50 == 0: print(">> GOAL REACHED")

    # Smoothing
    if curr_fwd < tgt_fwd: curr_fwd = min(tgt_fwd, curr_fwd + RAMP_STEP)
    elif curr_fwd > tgt_fwd: curr_fwd = max(tgt_fwd, curr_fwd - RAMP_STEP)
    
    if curr_turn < tgt_turn: curr_turn = min(tgt_turn, curr_turn + RAMP_STEP)
    elif curr_turn > tgt_turn: curr_turn = max(tgt_turn, curr_turn - RAMP_STEP)

    # Motors (Exact Working Logic from Code A)
    for i in range(18):
        val = A[i] * math.sin(2*math.pi*FREQ*now + P[i])
        if i % 3 == 0: 
            is_right = (i < 9)
            mod = (curr_fwd + curr_turn) if is_right else (curr_fwd - curr_turn)
            val *= max(-1.0, min(1.0, mod)) # NO negative sign, exactly as requested
        motors[i].setPosition(val + D[i])

    if cnt % 20 == 0 and curr_wp < len(waypoints):
        print(f"WP:{curr_wp} | Dist:{dist:.2f} | Err:{int(math.degrees(err))} | Cmd F:{curr_fwd:.2f} T:{curr_turn:.2f}")