# Track-Following Training Requirements

## Overview
Your system is already designed for waypoint-based navigation. You've successfully created the Silverstone track visualization in `plot.py`. Now you need to integrate this track into the training pipeline.

## What's Already Working ✓
1. **Plot system** - `plot.py` loads GeoJSON track, converts to meters, generates boundaries
2. **Plotting functions** - `plotting.py` has geometry functions for distance calculations
3. **Waypoint system** - `Explorer` and `CrowdSim` already support waypoint-based navigation (`w_points`)
4. **Reward system** - Multiple reward components exist: `R_way_point_dist`, `R_wp`, `R_wall_min_dist`, `R_col_wall`
5. **No humans** - Your config already has `human_num = 0` ✓

## What You Need to Do

### 1. **Integrate Track into Environment** (`crowd_sim.py`)
   - **Current state**: Uses hardcoded L-shaped obstacles from lines 145-160
   - **What to change**: 
     - Import `load_track()` and `generate_track_boundaries()` from `plot.py`
     - Replace hardcoded obstacles with track boundaries
     - Store centerline as waypoints for robot to follow
     - Set track boundaries as ORCA obstacles (for collision detection)

   **Key modifications needed in `CrowdSim.configure()` method**:
   ```
   - Load centerline from plot.py
   - Generate inner/outer boundaries
   - Create waypoints from centerline (sample every N meters for efficiency)
   - Store boundaries as obstacles_vertices for collision detection
   ```

### 2. **Update Environment Configuration** (`env.config`)
   - Current: Generic square/circle scenarios
   - Needed:
     - Add track-specific parameters
     - Define robot start position on track (e.g., first waypoint)
     - Set initial orientation (tangent to track at start)
     - Adjust collision penalties for wall hits vs. out-of-bounds

   **Suggested additions to `[env]` section**:
   ```
   track_type = silverstone
   initial_waypoint_index = 0
   distance_to_next_waypoint = 50  # meters (sample waypoint every X meters)
   ```

### 3. **Reset Method for Track** (`crowd_sim.py`)
   - **Current**: Uses `reset(case_id, phase, episode_id)` with hardcoded scenarios
   - **Needed**: Modify to:
     - Place robot at track starting point
     - Set initial velocity aligned with track
     - Set first goal as first waypoint
     - Initialize with no humans/obstacles except track boundaries

### 4. **Verify Reward Function** (`crowd_sim.py` - `step()` method)
   - **Check these rewards are present and properly configured**:
     - `R_goal` - positive reward for reaching waypoint
     - `R_way_point_dist` - shaped reward for distance to current waypoint
     - `R_col_wall` - negative for hitting track boundaries
     - `R_wall_min_dist` - penalty if getting too close to walls
   
   - **Remove/disable**:
     - Human-related discomfort penalties (already N/A since `human_num=0`)

### 5. **Robot Initialization** (`crowd_sim.py`)
   - **Current initialization location**: Center of map
   - **Needed**: 
     - Calculate position at track start (first centerline point)
     - Set initial velocity to follow track tangent
     - Check robot radius doesn't exceed track width

### 6. **Policy Configuration** (optional)
   - Current `policy.config` should work as-is for SARL/LSTM policies
   - Verify `query_env = true` if you want policies to use environmental data
   - Unicycle kinematics in `[action_space]` matches a vehicle track-following scenario well

---

## File Dependencies
```
plot.py                    → Provides load_track(), generate_track_boundaries()
plotting.py                → Provides distance/geometry functions
crowd_sim.py               → Main environment (NEEDS MODIFICATION)
env.config                 → Configuration (NEEDS ADDITION)
explorer.py                → Handles training loop (no changes needed)
train.py                   → Training script (no changes needed)
test.py                    → Testing script (no changes needed)
```

## Implementation Order
1. Create a **new config section** in `env.config` for track parameters
2. Modify **`CrowdSim.configure()`** to load track instead of L-obstacles
3. Modify **`CrowdSim.reset()`** to initialize robot at track start
4. Verify **reward calculations** in `CrowdSim.step()` 
5. Test with `test.py --visualize` to confirm robot spawns on track
6. Run training with `train.py`

---

## Key Questions to Consider
- **Track sampling**: Every X meters, extract a waypoint. Recommendation: 30-50m intervals for efficiency
- **Robot start position**: At beginning of track? Or randomized along track?
- **Goal point succession**: Does robot follow waypoints sequentially, or is goal always "lap the track"?
- **Speed control**: Should robot maintain constant speed, or learn to accelerate/brake?

---

## Next Steps
Once you modify `crowd_sim.py` to load the track, the training pipeline should work without other changes.
**Start with integration point: `CrowdSim.configure()` method around line 170.**
