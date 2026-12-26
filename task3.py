'''
*****************************************************************************************
*  Niti Vahan (NV) Theme of eYRC 2026-27  -  Task 3A : Mini Theme Run
*
*  One script that drives the whole lap:
*      lane following (2A) + sign / obstacle detection (2B) + ArUco parking (2C)
*  with a small state machine on top:
*      FOLLOW -> HALT (Hospital, 5 s sim time) -> FOLLOW (speed zone, lane changes,
*             marker search) -> PARK -> DONE
*****************************************************************************************
'''

# Team ID:          4871
# Author List:      Riza Imran, Shambhavi Sinha, Kashvi Nayyar, Yashmita
# Filename:         task3.py
# Functions:        connect_and_locate, read_frame, drive, detect_lane, compute_control,
#                   detect_signs, detect_obstacle, obstacle_in_own_lane, parking_manoeuvre,
#                   find_marker, SignTracker.update, PoseEstimator.update, main
# Global variables: see the section headers below

import sys
import time
import math
import argparse

import cv2
import numpy as np

from coppeliasim_zmqremoteapi_client import RemoteAPIClient


# =====================================================================
# SCENE CONSTANTS
# =====================================================================
VISION_SENSOR = '/Niti_Vahan/Camera_joint/Cuboid/visionSensor'
STEER_LEFT    = '/steeringLeft'
STEER_RIGHT   = '/steeringRight'
MOTOR_LEFT    = '/motorLeft'
MOTOR_RIGHT   = '/motorRight'

# Vehicle geometry
WHEELBASE    = 0.120
TRACK_WIDTH  = 0.110
WHEEL_OFFSET = 0.0275
MAX_STEER    = math.radians(40)        # lane following limit
PARK_STEER_LIMIT = math.radians(45)    # parking limit (as in Task 2C)

# Official speed limits (rad/s sent to the drive motors)
LIMIT_NORMAL = 3.0
LIMIT_ZONE   = 1.2
# What we actually command: a little under each limit, for safety margin
NORMAL_SPEED = 2.8                     # limit 3.0 (was 2.0, then 2.6). 0.2 rad/s of margin under the limit
ZONE_SPEED   = 1.19                    # Speed 40 zone  (limit 1.2)

ARUCO_DICT = cv2.aruco.DICT_4X4_50
TARGET_ID  = 1          # bay marker id. Override with --bay 0. (None = accept any marker - risky)

# =====================================================================
# TUNING BLOCK  -  these are PLACEHOLDERS. Run with --debug on Easy/Medium and
# read the printed areas to set them properly.
# =====================================================================
HALT_AT_SECOND_SIGN   = True   # Hard arena: the pickup point is BETWEEN the two Hospital signs, so ignore the 1st sign and halt at the 2nd
FIRST_SIGN_PEAK       = 3500   # px: the 1st Hospital sign has been passed once it was seen at least this big...
SIGN_GAP_S            = 3.0    # sim s: ...and then out of view for this long -> the next Hospital sign is the 2nd one
HALT2_AREA            = 2100   # px: halt when the 2nd Hospital sign is this big (bigger = stops further along the road).
                               # Was 1300, which stopped 2.5 cm SHORT of the pickup patch (portal feedback). The patch is 20 cm
                               # long, so we need ~12 cm further on = mid-patch. ~90 px per cm near this value.
HALT2_APPROACH_FRAC   = 0.5    # creep once the 2nd sign is this fraction of HALT2_AREA
HOSPITAL_SIGN_INDEX   = 1      # halt at the Nth Hospital sign you see (1 = the first)
HALT_AREA             = 6000   # px: halt once the Hospital sign is at least this big
HALT_LOST_FRAC        = 0.7    # if the Hospital sign vanishes after reaching this fraction of HALT_AREA, halt anyway
HALT_SECONDS          = 5.1    # sim seconds held at rest, counted from the moment rest is confirmed (5 s required)
HALT_AREA_LO          = 2000   # px: at rest, Hospital sign area below this = stopped too SHORT of the pickup patch -> nudge forward
HALT_AREA_HI          = 2650   # px: at rest, Hospital sign area above this = stopped too FAR -> nudge back
HALT_AREA_AIM         = 2300   # px: target area when nudging (where the last good stop rested)
HALT_ADJUST_SPEED     = 0.3    # rad/s while nudging (far below both speed limits)
HALT_ADJUST_MAX       = 2      # at most this many nudges
HALT_ADJUST_TIMEOUT   = 10.0   # sim s: give up a nudge after this long
HALT_CHECK_EVERY      = 1.0    # sim s: during the 5 s hold, re-check every this often that the car has not moved
HALT_DRIFT_DIFF       = 1.0    # camera-image change vs the rest frame that counts as "moved"
HALT_DRIFT_AREA       = 100    # px: Hospital sign size change vs rest (about 1 cm) that counts as "moved"
HALT_RESTART_MAX      = 2      # at most this many hold restarts (stops a false alarm from looping)
HALT_APPROACH_FRAC    = 0.5    # slow down once the Hospital sign is this fraction of HALT_AREA
HALT_APPROACH_SPEED   = 1.0    # rad/s on the final approach, so the stop is accurate
ZONE_EXIT_DELAY       = 1.5    # sim s to stay slow after the 2nd Speed 40 sign leaves view
ZONE_ENTER_AREA       = 1200   # px: the zone speed cap starts once the 1st Speed 40 sign is this big (it is sighted far earlier; was 2000 = already level with the sign)
ZONE_ENTER_PEAK_LOST  = 1000   # px: ...or once it was seen this big and has dropped out of view (safety net)
PRE_ZONE_SETTLE_S     = 3.0    # sim s: after a lane change made before the zone, keep zone speed while the car settles
OBSTACLE_TRIGGER_AREA = 2500   # px: start lane change once an in-lane obstacle is this big
HOSP_MIN_GAP_S        = 12.0   # sim s: the 2nd Hospital sign is the one sighted this long after the 1st (arms the halt even if the
                               # 1st sign never reached FIRST_SIGN_PEAK - in the last run it did not, the halt was missed and the car
                               # halted at the 1st sign at the end of the lap instead)
HALT_PURE_MAX_S       = 25.0   # sim s: 'pure centring' for the halt approach is only used this long after the 2nd sign is sighted
EARLY_OBS_AREA        = 6000   # px: an obstacle this big may start the lane change EARLY (before the strict lane test works)...
EARLY_OBS_MIN_BY      = 0.42   # ...once its base is below this fraction of the image height (~0.35 m ahead), ...
EARLY_OBS_TOL         = 0.75   # ...it is roughly in my lane (relaxed test, fraction of a lane width) ...
                               # ...AND the white divider seen at the obstacle's own row is on its far side (local test).
                               # A lane change needs ~0.26 m of road; the strict test only said 'in my lane' at ~0.13 m (area 48000).
LOST_SPEED            = 0.6    # rad/s while the lane lines are lost (steering is frozen then)
FORCE_MISS_MAX        = 20     # frames the forced divider side may be missed before the other side is accepted
PARK_SIGN_MIN_AREA    = 400    # px: Parking sign must be this big before parking is armed
PARK_APPROACH_SPEED   = 1.0    # rad/s once the marker is close (and inside the PARK state)
PARK_SEEK_SPEED       = 2.0    # rad/s on the right-hand straight while parking is armed but the marker is still far / unseen
PARK_SLOW_FWD         = 1.8    # m: slow to PARK_APPROACH_SPEED once the marker is seen this close
START_CAP_S           = 12.0   # sim s at the start with a lower speed cap: the first right-hand bend is where the car left the road
START_CAP_SPEED       = 2.0    # rad/s
START_SOFT_S          = 7.0    # sim s after the tool starts: GENTLE START. The car spawns ~60 px off the lane centre; the first frame
                               # commanded -0.4..-0.57 rad of steering at 1.7-2.0 rad/s, then had to swing back (+0.36): a swerve
                               # right beside the bay's yellow edge. For the first seconds: slow, P-only steering, steering capped.
START_SOFT_SPEED      = 1.0    # rad/s
START_SOFT_STEER      = 0.30   # rad
LANE_CHANGE_SPEED     = 1.5    # rad/s while changing lane
LANE_CHANGE_RAMP      = 1.5    # sim s over which the sideways shift is ramped in
LANE_CHANGE_TIMEOUT   = 8.0    # sim s before a lane change is abandoned
OBSTACLE_MIN_BY_FRAC  = 0.38   # judge "in my lane" once the obstacle base is below this fraction of image height
PARK_START_RHO        = 1.10   # m: hand over to parking when the marker is this FAR AWAY (straight-line distance).
PARK_ARM_RHO          = 1.30   # m: ...and 'parking armed' (zone cap lifted, slow approach) a little earlier than that.
                               # Distance is the one number from the marker that is reliable: the sideways/heading split
                               # drifts (see the log: lat 0.79 -> 0.44 while the car drove dead straight). From the S-bend the
                               # marker is never closer than ~1.4 m, on the right-hand straight it passes 1.15 m ~8 s before the bay.
PARK_LAT_MAX          = 1.50   # m: sanity limit on the sideways estimate
PARK_START_LAT        = 0.35   # (unused)
PARK_START_FWD        = 1.00   # m: ...and this near. (Was 1.0 / 1.5 m: the bay marker is visible ACROSS THE GRASS from the
                               # S-bend, and the car drove straight over the grass at it. From the road next to the bay the
                               # marker is only ~0.2-0.3 m to the side.)
PARK_FALLBACK_FWD     = 0.50   # m: hand over once this close if the distance trigger was somehow missed
PARK_FALLBACK_LAT     = 0.90   # m
PARK_START_HEAD       = 0.30   # rad: car must be lined up with the bay (heading error below this) to start parking.
                               # From the S-bend the marker is visible across the grass at ~1 m, but the car points
                               # 30-60 deg away from the bay axis there - that is what stops the grass shortcut.
PARK_FALLBACK_HEAD    = 0.55   # rad
PARKING_ENABLED       = True   # False = END THE RUN when the car reaches the bay (no parking). Reason (portal rules): parking is worth
                               # +10, but the 35-50 s it takes costs 0.5 mark/s = 17-25 marks, and it is the part that put the
                               # car on grass / at the wrong end of the bay. Even a perfect 49 s parking scores LOWER than not parking.
                               # Set True to bring the parking manoeuvre back.
RETURN_TO_BAY_LANE    = False  # the task says: change lane ONLY for an obstacle, never go back afterwards. Parking is
                               # started from whichever lane the car is in (the 2C routine handles the sideways offset).
PARK_LANE_CURVE_MAX   = 70.0   # px (the straight reads -30..-50 here; the S-bend reads +100..+120): the handover also needs the car ON the road (lane lines found) and on a straight
PARK_SIGN_NEAR_AREA   = 1200   # px: if the 2nd Speed 40 sign was missed, a Parking sign this big (= really close) still arms parking
SIGN_MAX_AREA         = 15000  # px: a red 'sign' bigger than this is really the obstacle
LC_COOLDOWN           = 3.0    # sim s after a lane change before another may start
SIGN_EVERY            = 2      # run the sign detector every Nth frame (speed)
CONFIRM_DETECTIONS    = 2      # consecutive detections needed to count a sign
RESIGHT_GAP           = 3.0    # sim s a sign must be gone before it can count again

DEBUG = False


# =====================================================================
# COPPELIASIM CONNECTION + I/O
# =====================================================================
def connect_and_locate():
    try:
        sim = RemoteAPIClient().getObject('sim')
        sim.getSimulationTime()
    except Exception as err:
        raise ConnectionError(
            "Could not connect to CoppeliaSim. Is it running with the Task 3 scene open?"
        ) from err

    handles = {}
    for name, path in (('vision_sensor', VISION_SENSOR),
                       ('steer_left', STEER_LEFT),
                       ('steer_right', STEER_RIGHT),
                       ('motor_left', MOTOR_LEFT),
                       ('motor_right', MOTOR_RIGHT)):
        try:
            handles[name] = sim.getObject(path)
        except Exception as err:
            raise RuntimeError(f"Could not find scene object: {path}") from err
    return sim, handles


def read_frame(sim, handles):
    '''One camera frame as BGR (render on demand, flip rows, RGB->BGR).'''
    sim.handleVisionSensor(handles['vision_sensor'])
    img, res = sim.getVisionSensorImg(handles['vision_sensor'], 0)
    if len(img) == 0:
        return None
    frame = np.frombuffer(img, dtype=np.uint8).reshape((res[1], res[0], 3))
    frame = cv2.flip(frame, 0)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def ackermann_wheel_angles(delta):
    if abs(delta) < 0.0001:
        return 0.0, 0.0
    half_track = (TRACK_WIDTH / 2.0) - WHEEL_OFFSET
    t = math.tan(delta)
    left = math.atan(WHEELBASE * t / (WHEELBASE - half_track * t))
    right = math.atan(WHEELBASE * t / (WHEELBASE + half_track * t))
    return left, right


_last_cmd_speed = 0.0


def drive(sim, handles, left_angle, right_angle, speed):
    global _last_cmd_speed
    _last_cmd_speed = float(speed)
    sim.setJointTargetPosition(handles['steer_left'], float(left_angle))
    sim.setJointTargetPosition(handles['steer_right'], float(right_angle))
    sim.setJointTargetVelocity(handles['motor_left'], float(speed))
    sim.setJointTargetVelocity(handles['motor_right'], float(speed))


# =====================================================================
# TASK 2A  -  LANE DETECTION + CONTROL
# =====================================================================
_BASE_W = 640.0
_HALF_LANE = 157.0
_half_est = {}
_cache = {}
_last_white_right = None
# per-frame lane geometry (warped space), used to place obstacles in a lane
_geom = {'wf': None, 'yf': None, 'lane_w': None}

KP = 0.006
K_CURVE = 0.015        # rad per bird's-eye px of bend ahead. 0 = old behaviour. TUNE.
LOOKAHEAD_ROW = 0.58   # bird's-eye row (fraction of height) used to look at the bend
CURVE_CLAMP = 120.0    # px, limit on the bend signal
FF_MAX = 0.45          # rad, cap on the bend feed-forward (it used to reach 1.8 and beat the lane-change offset)
_last_delta = 0.0
_force_white_right = None   # None = detect the divider side; False/True = it is known (see detect_lane)
_force_miss = 0

# --- off-road protection (portal: "OFF THE ROAD ... -30 each time") ---------------------------
# The car drives in the INNER lane (white divider on its left, yellow road edge on its right), so
# every bend toward the yellow edge is a corner it can cut across the line. Three layers:
#   1. slow down for a bend BEFORE entering it (steering lags, so slowing on steering alone is late)
#   2. lean toward the divider before a bend toward the yellow edge
#   3. if the car is nearly on the yellow edge anyway, push the target away from it
# All px values are in the 640 px wide image. They are first guesses: read the STATUS / EDGE log
# lines (curve=, gap=) from a practice lap and tune.
CORNER_SLOW_FROM = 20.0   # px of bend signal where the corner slow-down starts
CORNER_SLOW_FULL = 70.0   # px of bend signal where it is at its maximum
CORNER_SLOW      = 0.40   # fraction of speed removed at the maximum bend
CORNER_MIN_SPEED = 1.5    # rad/s: a bend alone never slows the car below this
CORNER_BIAS_PX   = 20.0   # max px the target moves toward the divider before a bend toward the yellow edge
INNER_FF_SCALE   = 0.70   # bend feed-forward is multiplied by this for a bend TOWARD the yellow edge. The full
                          # feed-forward (up to 0.45 rad) turns in too early and cuts that corner (see screenshots).
INNER_FF_MAX     = 0.32   # rad: hard cap on the feed-forward for such a bend
TURN_LEAN_PER_RAD = 90.0   # px of extra outward lean per rad of steering toward the yellow (inner) side: the inner REAR wheel tracks
                           # 2-4 cm inside the front wheels in a tight bend while the camera (looking ahead) still reports plenty of room
TURN_LEAN_MAX    = 32.0    # px cap; fades out between 0.35 and 0.60 rad (the controller already sits far out when the steering is that big)
TURN_SLOW_STEER  = 0.25    # rad: above this steering angle (while following a lane) ...
TURN_SLOW_SPEED  = 1.7     # rad/s: ... do not exceed this speed (the exit of the first corner was taken at up to 2.4)
EDGE_SLOW_FRAC   = 0.40   # slow down only when the clearance is below this (the push-away below starts at EDGE_SAFE_FRAC)
EDGE_SLOW        = 0.7    # speed multiplier while the clearance is below EDGE_SAFE_FRAC
EDGE_SAFE_FRAC   = 0.52   # keep the car centreline at least this fraction of a lane width from the yellow edge (0.5 = centred)
EDGE_GAIN        = 1.5    # extra target shift (px) per px of clearance missing below EDGE_SAFE_FRAC
EDGE_WARN_FRAC   = 0.42   # log an EDGE line when the clearance drops below this


def _get_transforms(w, h):
    key = (w, h)
    if key not in _cache:
        src = np.float32([[w * 0.42, h * 0.45], [w * 0.62, h * 0.45],
                          [w, h], [0, h]])
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        _cache[key] = (cv2.getPerspectiveTransform(src, dst),
                       cv2.getPerspectiveTransform(dst, src))
    return _cache[key]


def _nearest_cluster(xs, centre, gap=30):
    '''Of the separate groups of pixel columns in xs, keep the one nearest the
    image centre. Stops things beside the road (the parking bay's own yellow
    outline, white markers, signs) from dragging the line estimate sideways.'''
    xs = np.sort(xs)
    breaks = np.where(np.diff(xs) > gap)[0]
    if len(breaks) == 0:
        return xs
    groups = np.split(xs, breaks + 1)
    return min(groups, key=lambda g: abs(g.mean() - centre))


def _find_points(mask, h, n_bands=12, centre=None):
    points = []
    band_h = h // 20
    for i in range(n_bands):
        y1 = h - (i + 1) * band_h
        y2 = h - i * band_h
        ys, xs = np.nonzero(mask[y1:y2, :])
        if centre is not None and len(xs) > 20:
            xs = _nearest_cluster(xs, centre)
        if len(xs) > 20:
            points.append((np.mean(xs), (y1 + y2) / 2))
    return points


def _fit_curve(points):
    if len(points) < 3:
        return None
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    return np.polyfit(ys, xs, 2)


def _to_orig_x(fit, eval_y, Minv):
    x_w = np.polyval(fit, eval_y)
    pt = np.array([[[x_w, eval_y]]], dtype=np.float32)
    return cv2.perspectiveTransform(pt, Minv)[0][0][0]


def _learn_half(w, measured):
    base = _HALF_LANE * w / _BASE_W
    if 0.4 * base < measured < 1.3 * base:
        _half_est[w] = 0.9 * _half_est.get(w, measured) + 0.1 * measured


def _default_lane_w(w, h):
    '''Lane width in warped pixels, derived from the 157 px half-lane.'''
    M, Minv = _get_transforms(w, h)
    half = _half_est.get(w, _HALF_LANE * w / _BASE_W)
    p = cv2.perspectiveTransform(
        np.float32([[[w / 2.0, h * 0.83]]]), Minv)[0][0]
    pts = np.float32([[[p[0] - half, p[1]], [p[0] + half, p[1]]]])
    q = cv2.perspectiveTransform(pts, M)[0]
    return float(abs(q[1][0] - q[0][0]))


def detect_lane(frame):
    global _last_white_right, _force_miss
    h, w = frame.shape[:2]
    center_x = -1
    lane = "unknown"
    curve = 0.0
    edge_gap = None          # centreline distance to the yellow edge, in lane widths (0.5 = centred)
    yellow_dir = 0           # image side the yellow edge is on: -1 left, +1 right, 0 unknown
    half = _half_est.get(w, _HALF_LANE * w / _BASE_W)
    _geom['wf'] = None
    _geom['yf'] = None

    try:
        M, Minv = _get_transforms(w, h)
        warped = cv2.warpPerspective(frame, M, (w, h))
        hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)

        white_mask = cv2.inRange(hsv, (0, 0, 150), (180, 50, 255))
        yellow_mask = cv2.inRange(hsv, (18, 100, 100), (38, 255, 255))
        eval_y = h * 0.83

        white_fit = None
        if _force_white_right is not None:
            # The divider side is known (the bay lane has it on the car's left). Look for it
            # ONLY on that side, so grey/white things on the other side (the parking bay,
            # signs, the ArUco board, the hospital) can never be mistaken for it.
            side_mask = white_mask.copy()
            if _force_white_right:
                side_mask[:, :w // 2] = 0
            else:
                side_mask[:, w // 2:] = 0
            white_fit = _fit_curve(_find_points(side_mask, h, centre=w / 2))
            _force_miss = 0 if white_fit is not None else _force_miss + 1
            # a stray white on the OTHER side (a sign, the hospital...) must not flip the divider side:
            # only accept the other side after FORCE_MISS_MAX misses in a row
            if white_fit is None and _force_miss >= FORCE_MISS_MAX:
                white_fit = _fit_curve(_find_points(white_mask, h, centre=w / 2))
        else:
            white_fit = _fit_curve(_find_points(white_mask, h, centre=w / 2))
        wx = None
        if white_fit is not None:
            wx = _to_orig_x(white_fit, eval_y, Minv)
            _last_white_right = bool(wx > w / 2)

        # only the yellow edge on the far side from the white divider
        if _last_white_right is True:
            yellow_mask[:, w // 2:] = 0
        elif _last_white_right is False:
            yellow_mask[:, :w // 2] = 0
        yellow_fit = _fit_curve(_find_points(yellow_mask, h, centre=w / 2))
        yx = None
        if yellow_fit is not None:
            yx = _to_orig_x(yellow_fit, eval_y, Minv)

        _geom['wf'] = white_fit
        _geom['yf'] = yellow_fit

        # How far the lane bends sideways between the near and a farther row, in
        # bird's-eye pixels (+ = bends right). ~0 on a straight, whatever the
        # car's offset, so it is a pure "the road turns ahead" signal.
        fits = [f for f in (white_fit, yellow_fit) if f is not None]
        if fits:
            y_far = h * LOOKAHEAD_ROW
            curve = float(np.mean([np.polyval(f, y_far) - np.polyval(f, eval_y)
                                   for f in fits]))
            curve = max(-CURVE_CLAMP, min(CURVE_CLAMP, curve))

        if wx is not None and yx is not None:
            center_x = int((wx + yx) / 2)
            _learn_half(w, abs(wx - yx) / 2)
            lw = abs(np.polyval(white_fit, eval_y) - np.polyval(yellow_fit, eval_y))
            base = _default_lane_w(w, h)
            if 0.5 * base < lw < 1.6 * base:
                old = _geom['lane_w']
                _geom['lane_w'] = lw if old is None else 0.9 * old + 0.1 * lw
        elif wx is not None:
            center_x = int(wx - half) if wx > w / 2 else int(wx + half)
        elif yx is not None:
            center_x = int(yx + half) if yx < w / 2 else int(yx - half)

        if _last_white_right is not None:
            yellow_dir = -1 if _last_white_right else 1
        elif yx is not None:
            yellow_dir = -1 if yx < w / 2 else 1
        if yx is not None and yellow_dir != 0:
            # signed: goes negative once the centreline is past the yellow line
            edge_gap = yellow_dir * (yx - w / 2.0) / (2.0 * half)

        if center_x != -1 and _last_white_right is not None:
            lane = "left" if _last_white_right else "right"
    except Exception as e:
        print("Lane detection error:", e)

    return {"center_x": int(center_x), "lane": str(lane), "w": w,
            "white_right": _last_white_right, "curve": curve,
            "edge_gap": edge_gap, "yellow_dir": yellow_dir}


def compute_control(detection, speed_cap=LIMIT_NORMAL, center_offset=0.0,
                    hold_cap=False, assist=False, pure=False, steer_cap=None):
    '''Returns left_angle, right_angle, speed.

    center_offset (px) shifts the target sideways - used for lane changes.
    speed_cap is a hard ceiling on the commanded speed.
    hold_cap=True drives AT the cap (used in the Speed 40 zone, where the
    steering-based slow-down below would only waste time).
    assist=True turns on the off-road protection (corner slow-down, lean away
    from the yellow edge). Used only while plainly following a lane.
    pure=True is for the final approach to the Hospital pickup: steer ONLY on the
    lane-centre error (no bend feed-forward, no lean, no bend slow-down), so the car
    sits exactly on the lane centre where the pickup patch is. The feed-forward and
    the lean both push the car sideways, and that made the last halt miss the 10 cm
    wide patch by 0.2 cm.
    '''
    global _last_delta
    center_x = detection.get("center_x", -1)
    image_center = detection.get("w", 640) / 2.0

    if center_x != -1:
        offset = center_offset
        bend = 0.0
        if assist and not pure:
            curve_px = detection.get("curve", 0.0)
            ydir = detection.get("yellow_dir", 0)
            bend = min(1.0, max(0.0, (abs(curve_px) - CORNER_SLOW_FROM)
                                / (CORNER_SLOW_FULL - CORNER_SLOW_FROM)))
            if ydir and curve_px * ydir > 0:
                # bend toward the yellow edge: lean toward the divider (opposite side)
                offset += -ydir * CORNER_BIAS_PX * bend
            if ydir and _last_delta * ydir < 0:
                _a = abs(_last_delta)
                _lean = TURN_LEAN_PER_RAD * _a if _a <= 0.35 else TURN_LEAN_MAX * max(0.0, (0.60 - _a) / 0.25)
                offset += -ydir * min(TURN_LEAN_MAX, _lean)
            gap = detection.get("edge_gap")
            if ydir and gap is not None and gap < EDGE_SAFE_FRAC:
                lane_px = 2.0 * _half_est.get(detection.get("w", 640),
                                              _HALF_LANE * detection.get("w", 640) / _BASE_W)
                offset += -ydir * (EDGE_SAFE_FRAC - gap) * lane_px * EDGE_GAIN
        # P term on the lane-centre error, plus a feed-forward from how much the
        # road bends ahead. Without it a P-only controller cuts the inside of
        # every bend (error needed to hold the steering = delta / KP).
        ff = max(-FF_MAX, min(FF_MAX, K_CURVE * detection.get("curve", 0.0)))
        if pure:
            ff = 0.0
            bend = 0.0
            offset = center_offset
        if assist and not pure and detection.get("yellow_dir", 0) and \
                detection.get("curve", 0.0) * detection["yellow_dir"] > 0:
            # bend toward the yellow edge: soften the feed-forward so the car does not turn in early
            ff = math.copysign(min(abs(ff) * INNER_FF_SCALE, INNER_FF_MAX), ff)
        delta = ((image_center - (center_x + offset)) * KP          # + = steer left
                 - ff)
        lim = MAX_STEER if steer_cap is None else steer_cap
        delta = max(-lim, min(lim, delta))
        _last_delta = 0.3 * _last_delta + 0.7 * delta
        speed = NORMAL_SPEED * (1 - 0.5 * abs(_last_delta) / MAX_STEER)
        if bend > 0.0:
            # take the SLOWER of the steering-based and the bend-based speed (they used to be
            # multiplied together, which slowed every bend twice)
            speed = min(speed, max(NORMAL_SPEED * (1 - CORNER_SLOW * bend), CORNER_MIN_SPEED))
        if assist and not pure and detection.get("edge_gap") is not None and detection["edge_gap"] < EDGE_SLOW_FRAC:
            speed *= EDGE_SLOW
        if assist and not pure and abs(_last_delta) > TURN_SLOW_STEER:
            speed = min(speed, TURN_SLOW_SPEED)
        if hold_cap:
            speed = speed_cap
    else:
        speed = LOST_SPEED                   # line lost: hold steering, crawl

    left_angle, right_angle = ackermann_wheel_angles(_last_delta)
    return left_angle, right_angle, min(speed, speed_cap)


# =====================================================================
# TASK 2B  -  SIGN + OBSTACLE DETECTION
# =====================================================================
SIGN_LABELS = ("School", "Speed40", "Parking", "Hospital")


def detect_signs(image):
    detections = []
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    red_low = cv2.inRange(hsv, (0, 110, 60), (10, 255, 255))
    red_high = cv2.inRange(hsv, (170, 110, 60), (180, 255, 255))
    red_mask = cv2.bitwise_or(red_low, red_high)
    blue_mask = cv2.inRange(hsv, (95, 140, 40), (130, 255, 255))
    white_mask = cv2.inRange(hsv, (0, 0, 145), (180, 70, 255)) > 0

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        box_area = w * h
        if area < 250 or area > SIGN_MAX_AREA:   # too small, or really the obstacle
            continue
        red_pixels = cv2.countNonZero(red_mask[y:y + h, x:x + w])
        if red_pixels / box_area > 0.45:    # solid red blob = obstacle, not a sign
            continue
        label = "Speed40" if area / box_area > 0.65 else "School"
        detections.append({"label": label, "area": int(area)})

    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        if area < 600:
            continue
        if not 0.5 < w / h < 2:
            continue
        # FIX: was  x + w - x // 5  (typo) - must be  w // 5
        middle = white_mask[y + h // 5:y + h - h // 5, x + w // 5:x + w - w // 5]
        if middle.size == 0 or middle.mean() < 0.2:
            continue
        mh, mw = middle.shape
        corner = middle[int(mh * 0.6):, int(mw * 0.6):]
        label = "Hospital" if corner.mean() > 0.28 else "Parking"
        detections.append({"label": label, "area": int(area)})

    return detections


def detect_obstacle(image):
    '''Solid red blob. Also returns where its base touches the ground (bx, by).'''
    MIN_AREA = 400
    MIN_SOLID = 0.85

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = (cv2.inRange(hsv, (0, 100, 70), (10, 255, 255)) |
            cv2.inRange(hsv, (170, 100, 70), (180, 255, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    best_area, bx, by = 0, -1, -1
    for contour in contours:
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area < MIN_AREA:
            continue
        filled = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(filled, [contour], -1, 255, thickness=-1)
        colour_pixels = cv2.countNonZero(cv2.bitwise_and(filled, mask))
        if colour_pixels / hull_area < MIN_SOLID:
            continue                         # has holes -> a sign
        if colour_pixels > best_area:
            best_area = colour_pixels
            x, y, w, h = cv2.boundingRect(contour)
            bx, by = x + w // 2, y + h       # bottom-centre = ground contact

    return {"present": best_area > 0, "area": int(best_area), "bx": bx, "by": by}


def _lane_x_at(f, y, y_top):
    '''Lane-line x at row y. Beyond the fitted rows (y < y_top) continue along
    the line's tangent, so far obstacles on a bend are still placed correctly.'''
    if y >= y_top:
        return float(np.polyval(f, y))
    x0 = float(np.polyval(f, y_top))
    slope = float(np.polyval(np.polyder(f), y_top))
    return x0 + slope * (y - y_top)


def obstacle_in_own_lane(obs, frame_shape, tol=0.45):
    '''Is the obstacle in the lane the car is driving in?

    The obstacle's ground-contact point is mapped into the bird's-eye view,
    where lanes have constant width, and compared with the own-lane bounds
    (white divider <-> far yellow edge) fitted by detect_lane().
    '''
    h, w = frame_shape[:2]
    if not obs["present"] or obs["by"] < OBSTACLE_MIN_BY_FRAC * h:
        return False                         # too far away to judge

    M, _ = _get_transforms(w, h)
    xw, yw = cv2.perspectiveTransform(
        np.float32([[[obs["bx"], obs["by"]]]]), M)[0][0]
    y_top = h - 12 * (h // 20)               # rows the lane fits are valid on
    yc = min(float(yw), float(h))

    W = _geom['lane_w'] or _default_lane_w(w, h)
    wf, yf = _geom['wf'], _geom['yf']
    if wf is not None and yf is not None:
        a, b = _lane_x_at(wf, yc, y_top), _lane_x_at(yf, yc, y_top)
        lo, hi = min(a, b), max(a, b)
    elif wf is not None:
        wx = _lane_x_at(wf, yc, y_top)
        lo, hi = (wx - W, wx) if _last_white_right else (wx, wx + W)
    elif yf is not None:
        yx = _lane_x_at(yf, yc, y_top)
        lo, hi = (yx, yx + W) if yx < w / 2 else (yx - W, yx)
    else:
        lo, hi = w / 2 - W / 2, w / 2 + W / 2

    return abs(xw - (lo + hi) / 2) < tol * (hi - lo)


def obstacle_side_local(frame, obs, white_right):
    '''True = the white divider lies on the FAR side of the obstacle from the divider-side I am on, i.e. the
    obstacle is in MY lane; False = it is in the other lane; None = no dash visible at that row.

    It looks only at the obstacle's own image row, so it does not depend on how the lane curves ahead
    (which is what made the lane-fit test late in the S-bend).'''
    if white_right is None or not obs.get('present'):
        return None
    h, w = frame.shape[:2]
    by, bx = int(obs['by']), int(obs['bx'])
    y0, y1 = max(0, by - 14), min(h, by - 2)
    if y1 <= y0:
        return None
    hsv = cv2.cvtColor(frame[y0:y1], cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 205), (180, 40, 255)) > 0
    counts = white.sum(axis=0)
    half = int(0.5 * math.sqrt(max(obs['area'], 1)) + 10)        # skip the obstacle's own columns
    cols = np.where(counts > 0)[0]
    cols = cols[np.abs(cols - bx) > half]
    if cols.size == 0:
        return None
    groups, start = [], 0
    for i in range(1, len(cols) + 1):
        if i == len(cols) or cols[i] - cols[i - 1] > 12:
            g = cols[start:i]
            if counts[g].sum() >= 8:
                groups.append((float(g.mean()), int(counts[g].sum())))
            start = i
    groups = [g for g in groups if abs(g[0] - bx) <= 260]
    if not groups:
        return None
    gx = min(groups, key=lambda g: abs(g[0] - bx))[0]
    return (gx > bx) if white_right else (gx < bx)


# =====================================================================
# SIGN TRACKER  -  turns per-frame detections into counted "sightings"
# =====================================================================
class SignTracker:
    '''Counts each physical sign once, however many frames it stays in view.

    A sign counts as seen after CONFIRM_DETECTIONS detections in a row, and
    can only count again after it has been gone for RESIGHT_GAP sim seconds.
    '''

    def __init__(self):
        self.count = {k: 0 for k in SIGN_LABELS}
        self.streak = {k: 0 for k in SIGN_LABELS}
        self.last_seen = {k: -1e9 for k in SIGN_LABELS}
        self.armed = {k: True for k in SIGN_LABELS}

    def update(self, detections, t):
        '''Returns (max area per label this frame, list of new sightings).'''
        areas = {}
        for d in detections:
            areas[d["label"]] = max(areas.get(d["label"], 0), d["area"])

        new = []
        for k in SIGN_LABELS:
            if k in areas:
                self.streak[k] += 1
                self.last_seen[k] = t
                if self.armed[k] and self.streak[k] >= CONFIRM_DETECTIONS:
                    self.count[k] += 1
                    self.armed[k] = False
                    new.append(k)
            else:
                self.streak[k] = 0
                if t - self.last_seen[k] >= RESIGHT_GAP:
                    self.armed[k] = True
        return areas, new


# =====================================================================
# TASK 2C  -  ARUCO PARKING  (copied from task2c.py; your tuned values)
# =====================================================================
K_H        = 8.0    # was 8: the portal run still stopped ~13 deg crooked; this straightens faster (model: ~12 -> ~3-7 deg)
K_LIN      = 20.0
ALPHA      = 0.7
KAP        = 4.0
HD_MAX     = 0.70
STEER_MAX  = 0.75
SPEED_MAX  = 1.0
SPEED_MIN  = 0.6
STOP_LEAD  = 0.0
SETTLE     = 10
LOST_LIMIT = 40
EASE_AFTER = 5
_L         = 0.12
BAY_MIDDLE_FORWARD = 0.15   # was 0.19 (portal: 1.8 cm outside). NOT lower than ~0.14: the marker leaves the camera's view at fwd=0.137,
                            # and at 0.13 the routine never saw its stop point and drove blind for 7.7 s onto the marker board.
PARK_NEAR_LOST_FWD = 0.22   # if the marker vanishes when it was already this close, we have arrived: stop (do not creep on blind)
PARK_NEAR_LOST_FRAMES = 3
PARK_TAPER  = 0.25          # was 0.25: slow down over the last 0.15 m instead of 0.25 m
PARK_CRUISE_SPEED = 1.0     # rad/s on the STEADY diagonal leg only (heading already on target, no steering): straight driving, safe to go faster
PARK_DRIVE_SPEED  = 1.0     # ceiling in the PARK state (the manoeuvre itself still asks for <= 1.0 everywhere except the cruise leg)
# Task 3 parking approach (replaces the 2C law "acos(1 - KAP*lat), capped at 0.70 rad"). In Task 2C the car starts nearly
# lined up with the bay; in Task 3 it arrives from the road with ~0.5 m of sideways offset. The 2C law then aims 40 deg at
# the bay and only straightens in the last centimetre, so it stopped ~30-40 deg crooked (or, with a bad heading, beside the
# bay). This law aims steeper first (up to 63 deg) and straightens in proportion to the remaining offset.
# Simulated over 300 start conditions: median offset 0.02 m / heading 5 deg (2C law: 0.05 m / 31 deg).
PARK_HD_CAP = 1.10
PARK_HD_C   = 6.0

_S = {}


def reset_parking():
    _S.clear()
    _S.update({'lat': None, 'fwd': None, 'lost': 0, 'hold': 0,
               'last': (0.0, 0.0), 'st': None})


reset_parking()


def parking_manoeuvre(pose):
    '''Returns steering (rad, + = left), speed (rad/s), parked (bool).'''
    S = _S

    if S['hold'] > 0:
        S['hold'] += 1
        return 0.0, 0.0, S['hold'] > SETTLE

    if pose is None:
        S['lost'] += 1
        steer, speed = S['last']
        if (S['fwd'] is not None and S['fwd'] <= PARK_NEAR_LOST_FWD
                and S['lost'] >= PARK_NEAR_LOST_FRAMES):
            S['hold'] = 1                       # vanished up close = arrived
            return 0.0, 0.0, False
        if S['lost'] > EASE_AFTER:
            steer *= 0.9
            S['last'] = (steer, speed)
        if S['lost'] > LOST_LIMIT:
            if S['fwd'] is not None and S['fwd'] < 0.28:
                S['hold'] = 1
            return 0.0, 0.0, False
        return steer, min(speed, SPEED_MIN), False
    S['lost'] = 0

    f = pose['forward']
    h = pose['heading']
    raw = pose['lateral']
    S['lat'] = raw if S['lat'] is None else 0.5 * S['lat'] + 0.5 * raw
    lat = S['lat']
    S['fwd'] = f

    if f <= BAY_MIDDLE_FORWARD + STOP_LEAD:
        S['hold'] = 1
        return 0.0, 0.0, False

    hd = -math.copysign(min(PARK_HD_CAP, PARK_HD_C * abs(lat)), lat)
    curv = K_H * (hd - h)
    steer = math.atan(_L * curv)
    steer = min(max(steer, -STEER_MAX), STEER_MAX)

    taper = min(max((f - BAY_MIDDLE_FORWARD) / PARK_TAPER, 0.0), 1.0)
    speed = SPEED_MIN + (SPEED_MAX - SPEED_MIN) * taper
    if abs(lat) > 0.22 and abs(hd - h) < 0.10 and f > 0.40:
        speed = max(speed, PARK_CRUISE_SPEED)   # steady diagonal: heading on target, nothing to steer
    S['st'] = steer if S['st'] is None else ALPHA * S['st'] + (1 - ALPHA) * steer
    steer = S['st']
    S['last'] = (steer, speed)
    return steer, speed, False


# ---- marker + pose estimation (from the "do not edit" half of task2c.py) ----
IMG_W, IMG_H  = 640, 480
FOCAL_PX      = (IMG_W / 2) / np.tan(np.deg2rad(95.0) / 2)
CAMERA_MATRIX = np.array([[FOCAL_PX, 0, IMG_W / 2],
                          [0, FOCAL_PX, IMG_H / 2],
                          [0, 0, 1]])
CAM_PITCH     = np.deg2rad(30.0)
CAM_ABOVE_MK  = 0.176 - 0.110
CAM_AHEAD     = 0.047
MARKER_SIDE   = 0.060   # Hard arena marker (black square), measured: 0.096 made every distance ~1.6x too big
_HM           = MARKER_SIDE / 2
MARKER_CORNERS_3D = np.array([[-_HM, _HM, 0], [_HM, _HM, 0],
                              [_HM, -_HM, 0], [-_HM, -_HM, 0]], np.float32)
YAW_BLEND       = 0.12
YAW_GATE        = np.deg2rad(15.0)
AMBIGUITY_RATIO = 1.5


def find_marker(detector, frame, target_id):
    try:
        corners, ids, _ = detector.detectMarkers(frame)
    except Exception:
        return None
    if ids is None:
        return None
    best, best_area = None, -1.0
    for quad, marker_id in zip(corners, ids.flatten()):
        if target_id is not None and int(marker_id) != int(target_id):
            continue
        q = quad.reshape(4, 2)
        a = float(cv2.contourArea(q.astype(np.float32)))
        if a > best_area:
            best, best_area = q, a
    return best


class PoseEstimator:
    def __init__(self):
        self.heading = 0.0      # + = turned RIGHT (internal)
        self.rho = None

    @staticmethod
    def _bearing(corners):
        cx, cy = corners[:, 0].mean(), corners[:, 1].mean()
        xc = (cx - IMG_W / 2) / FOCAL_PX
        yc = (IMG_H / 2 - cy) / FOCAL_PX
        return float(np.arctan2(xc, np.cos(CAM_PITCH) + yc * np.sin(CAM_PITCH)))

    @staticmethod
    def _pnp(corners):
        _, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            MARKER_CORNERS_3D, corners.astype(np.float32), CAMERA_MATRIX,
            np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        sols = []
        for rv, tv, e in zip(rvecs, tvecs, np.array(errs).flatten()):
            R, _ = cv2.Rodrigues(rv)
            fwd = R.T @ np.array([0.0, 0.0, 1.0])
            sols.append((float(e), float(np.arctan2(fwd[0], -fwd[2])), tv.flatten()))
        sols.sort(key=lambda s: s[0])
        t = sols[0][2]
        rho = float(np.sqrt(max(t @ t - CAM_ABOVE_MK ** 2, 1e-6)))
        clear = len(sols) < 2 or sols[1][0] > AMBIGUITY_RATIO * max(sols[0][0], 1e-6)
        return (sols[0][1] if clear else None), rho

    def update(self, corners, last_steering):
        if corners is None:
            return None
        bearing = self._bearing(corners)
        yaw_seen, rho_now = self._pnp(corners)
        if self.rho is None:
            self.rho = rho_now
        rho_prev, self.rho = self.rho, 0.6 * self.rho + 0.4 * rho_now
        ds = min(max((rho_prev - self.rho) / max(np.cos(bearing), 0.3), 0.0), 0.01)
        self.heading -= np.tan(last_steering) / WHEELBASE * ds
        if yaw_seen is not None and abs(yaw_seen - self.heading) < YAW_GATE:
            self.heading += YAW_BLEND * (yaw_seen - self.heading)

        los = bearing + self.heading
        lateral_cam = -self.rho * np.sin(los)
        forward_cam = self.rho * np.cos(los)
        lateral_front = lateral_cam + (WHEELBASE / 2 - CAM_AHEAD) * np.sin(self.heading)
        forward = forward_cam + CAM_AHEAD * np.cos(self.heading)
        return {'lateral': float(-lateral_front), 'heading': float(-self.heading),
                'forward': float(forward), 'bearing': float(-bearing)}


# =====================================================================
# MAIN  -  state machine
# =====================================================================
def safe_signs(frame):
    try:
        return detect_signs(frame)
    except Exception:
        return []


def safe_obstacle(frame):
    try:
        return detect_obstacle(frame)
    except Exception:
        return {"present": False, "area": 0, "bx": -1, "by": -1}


def _gray_small(frame):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)


_TIMELINE = []
_TIMELINE_KEYS = ('HALT:', 'ZONE:', 'LANE_CHANGE', 'sign sighted', 'Parking sign seen', 'PARK:',
                  'DONE', 'EDGE:', '1st Hospital', '2nd Hospital')


def log(t, msg):
    print('[t=%7.2f] %s' % (t, msg), flush=True)
    if msg.startswith(_TIMELINE_KEYS):
        _TIMELINE.append((t, msg))


def main():
    global TARGET_ID, DEBUG, _force_white_right
    parser = argparse.ArgumentParser()
    parser.add_argument('--bay', type=int, choices=(0, 1), default=None)
    parser.add_argument('--debug', action='store_true')
    args, _ = parser.parse_known_args()
    if args.bay is not None:
        TARGET_ID = args.bay
    DEBUG = args.debug

    sim, handles = connect_and_locate()
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
        cv2.aruco.DetectorParameters())

    # The evaluator starts the simulation; we only wait for it.
    deadline = time.monotonic() + 120.0
    while sim.getSimulationState() != sim.simulation_advancing_running:
        if time.monotonic() > deadline:
            print('The simulation never started. Press Play, then run again.')
            return 1
        time.sleep(0.05)
    print('Simulation running - driving. Target marker id = %s' % TARGET_ID)

    tracker = SignTracker()
    estimator = PoseEstimator()
    state = 'FOLLOW'

    halt_done = False
    halt_pending = False
    park_armed = False
    halt_cmd_t = halt_rest_t = None
    hosp_hist = []
    adj_dir = 0
    adj_count = 0
    adj_t0 = 0.0
    rest_gray = None
    rest_area = None
    hold_restarts = 0
    still_frames = 0
    prev_gray = None

    lc_t0 = lc_dir = lc_offset_px = lc_start_side = None
    obstacle_streak = 0

    park_steering = 0.0
    frames = 0
    areas = {}
    zone2_last_seen = None
    zone_entered = False
    zone1_peak = 0
    zone1_lost = 0
    hosp_peak = 0
    hosp1_peak = 0
    hosp2_peak = 0
    hosp2_lost = 0
    hosp_absent_t = None
    hosp2_armed = False
    hosp_first_t = None
    hosp2_armed_t = None
    hosp2_seen_t = None
    lc_reason = 'strict'
    hosp_lost = 0
    status_t = -99.0
    lc_end_t = -99.0
    edge_warn_t = -99.0
    park_early_logged = False
    t_begin = None
    in_zone = False
    marker_fwd_last = None
    marker_seen_t = -99.0
    chk_prev_t = None
    chk_prev_zone = False
    chk_over_normal = 0.0       # s the commanded speed was above 3.0
    chk_over_zone = 0.0         # s above 1.2 while the code believed it was in the Speed 40 zone
    chk_zone_first = chk_zone_last = None
    chk_zone_max = 0.0
    chk_status_t = -99.0
    chk_spd_t = -99.0
    last_t = 0.0
    start_white_right = False  # bay lane = white divider on the car's LEFT (fixed for this arena; guessing it at start-up went wrong)
    wrong_lane_streak = 0
    _force_white_right = start_white_right   # bay lane: divider on the car's left
    last_det = None
    last_obs = 'obs -'

    try:
        while sim.getSimulationState() == sim.simulation_advancing_running:
            frame = read_frame(sim, handles)
            if frame is None:
                continue
            frames += 1
            t = sim.getSimulationTime()
            if t_begin is None:
                t_begin = t

            # ---------- signs (every Nth frame) ----------
            if frames % SIGN_EVERY == 0:
                areas, new = tracker.update(safe_signs(frame), t)
                for label in new:
                    log(t, 'sign sighted: %s (#%d, area %d)'
                        % (label, tracker.count[label], areas.get(label, 0)))
                # keep timing the 2nd Speed 40 sign while it is still in view
                if tracker.count['Speed40'] >= 2 and 'Speed40' in areas:
                    zone2_last_seen = t
                # the zone cap starts just before the 1st Speed 40 sign, not at first sighting
                if tracker.count['Speed40'] == 1 and not zone_entered:
                    a40 = areas.get('Speed40', 0)
                    zone1_peak = max(zone1_peak, a40)
                    if a40 >= ZONE_ENTER_AREA:
                        zone_entered = True
                        log(t, 'ZONE: 1st Speed 40 sign close (area %d) -> zone speed' % a40)
                    elif a40 == 0 and zone1_peak >= ZONE_ENTER_PEAK_LOST:
                        zone1_lost += 1
                        if zone1_lost >= 2:
                            zone_entered = True
                            log(t, 'ZONE: 1st Speed 40 sign lost (peak %d) -> zone speed' % zone1_peak)
                elif tracker.count['Speed40'] >= 2:
                    zone_entered = True
                if HALT_AT_SECOND_SIGN:
                    if tracker.count['Hospital'] >= 1 and hosp_first_t is None:
                        hosp_first_t = t
                    if tracker.count['Hospital'] >= 2 and hosp2_seen_t is None:
                        hosp2_seen_t = t
                    if (not hosp2_armed and tracker.count['Hospital'] >= 2 and hosp_first_t is not None
                            and t - hosp_first_t >= HOSP_MIN_GAP_S):
                        hosp2_armed = True
                        hosp2_armed_t = t
                        log(t, '2nd Hospital sign sighted (%.0f s after the 1st) -> halt armed' % (t - hosp_first_t))
                    if 'Hospital' in areas:
                        hosp_absent_t = None
                        if hosp2_armed:
                            hosp2_peak = max(hosp2_peak, areas['Hospital'])
                        else:
                            hosp1_peak = max(hosp1_peak, areas['Hospital'])
                    elif hosp_absent_t is None:
                        hosp_absent_t = t
                    if (not hosp2_armed and hosp1_peak >= FIRST_SIGN_PEAK
                            and hosp_absent_t is not None
                            and t - hosp_absent_t >= SIGN_GAP_S):
                        hosp2_armed = True
                        hosp2_armed_t = t
                        log(t, '1st Hospital sign passed -> waiting for the 2nd')
                    if hosp2_armed and not halt_done and not halt_pending:
                        if areas.get('Hospital', 0) >= HALT2_AREA:
                            halt_pending = True
                            log(t, '2nd Hospital sign close enough (area %d) -> halt queued'
                                % areas['Hospital'])
                        elif 'Hospital' not in areas and hosp2_peak >= 0.7 * HALT2_AREA:
                            hosp2_lost += 1
                            if hosp2_lost >= 2:
                                halt_pending = True
                                log(t, '2nd Hospital sign lost (peak %d) -> late halt' % hosp2_peak)
                if (not HALT_AT_SECOND_SIGN and not halt_done and not halt_pending
                        and tracker.count['Hospital'] == HOSPITAL_SIGN_INDEX
                        and areas.get('Hospital', 0) >= HALT_AREA):
                    halt_pending = True
                    log(t, 'Hospital close enough (area %d) -> halt queued'
                        % areas['Hospital'])
                # Parking is NOT armed from Parking signs any more: the blue panels of the Hospital
                # windows were read as a 'Parking sign' from the S-bend (t=119 s), which armed parking
                # in the middle of the Speed 40 zone. It is armed from the ArUco marker's distance below.
                # Safety net: if HALT_AREA was set too high the sign would pass
                # unnoticed and the run would never halt (-50) or park. If a
                # big Hospital sign disappears without a halt, halt right now.
                if (not HALT_AT_SECOND_SIGN and not halt_done and not halt_pending
                        and tracker.count['Hospital'] == HOSPITAL_SIGN_INDEX):
                    if 'Hospital' in areas:
                        hosp_peak = max(hosp_peak, areas['Hospital'])
                        hosp_lost = 0
                    elif hosp_peak >= HALT_LOST_FRAC * HALT_AREA:
                        hosp_lost += 1
                        if hosp_lost >= 2:
                            halt_pending = True
                            log(t, 'Hospital sign lost (peak area %d) -> late halt'
                                % hosp_peak)
            # One short status line per sim-second (always on) so a pasted
            # terminal log shows exactly what the car was doing and why.
            if t - status_t >= 1.0:
                status_t = t
                d = last_det or {}
                gap_d = d.get('edge_gap')
                status_msg = ('STATUS %s | lane=%s cx=%s steer=%.2f curve=%.0f gap=%s | cmd=%.2f zone=%d | %s | halt=%s armed=%s sp40=%d'
                              % (state, d.get('lane'), d.get('center_x'), _last_delta,
                                 d.get('curve', 0.0), '-' if gap_d is None else '%.2f' % gap_d,
                                 _last_cmd_speed, int(in_zone),
                                 last_obs, halt_done, park_armed, tracker.count['Speed40']))
                log(t, status_msg)
                if t - chk_status_t >= 10.0:
                    chk_status_t = t
                    _TIMELINE.append((t, status_msg))
            if DEBUG and frames % 10 == 0:
                log(t, 'state=%s areas=%s counts=%s'
                    % (state, areas, tracker.count))

            # Speed zone: starts at the 1st Speed 40 sign, and ends AT the 2nd one.
            # The 2nd sign is sighted from far away, so after sighting it we stay
            # slow until it has gone out of view (i.e. we have driven past it).
            in_zone = ((tracker.count['Speed40'] == 1 and zone_entered and not park_armed) or
                       (tracker.count['Speed40'] >= 2 and zone2_last_seen is not None
                        and t - zone2_last_seen < ZONE_EXIT_DELAY))
            if chk_prev_t is not None and t > chk_prev_t:
                dt_chk = t - chk_prev_t
                if _last_cmd_speed > LIMIT_NORMAL + 1e-6:
                    chk_over_normal += dt_chk
                if chk_prev_zone:
                    chk_zone_max = max(chk_zone_max, _last_cmd_speed)
                    if _last_cmd_speed > LIMIT_ZONE + 1e-6:
                        chk_over_zone += dt_chk
            chk_prev_t, chk_prev_zone, last_t = t, in_zone, t
            if in_zone:
                chk_zone_first = t if chk_zone_first is None else chk_zone_first
                chk_zone_last = t
            if t - chk_spd_t >= 5.0:
                chk_spd_t = t
                _TIMELINE.append((t, 'SPD  cmd=%.2f state=%s zone_cap=%d marker_fwd=%s'
                                  % (_last_cmd_speed, state, int(in_zone),
                                     '-' if marker_fwd_last is None or t - marker_seen_t > 1.0
                                     else '%.2f' % marker_fwd_last)))
            cap = ZONE_SPEED if in_zone else NORMAL_SPEED
            # Before the zone starts we may go fast, but a lane change (and the
            # few seconds after it) is driven at zone speed, as it always was.
            pre_zone = tracker.count['Speed40'] == 1 and not zone_entered
            if pre_zone and (state == 'LANE_CHANGE' or t - lc_end_t < PRE_ZONE_SETTLE_S):
                cap = min(cap, ZONE_SPEED)
            # creep up to the Hospital pickup so the stop lands inside the patch
            if HALT_AT_SECOND_SIGN:
                if (not halt_done and hosp2_armed
                        and areas.get('Hospital', 0) >= HALT2_APPROACH_FRAC * HALT2_AREA):
                    cap = min(cap, HALT_APPROACH_SPEED)
            elif (not halt_done and tracker.count['Hospital'] == HOSPITAL_SIGN_INDEX
                    and areas.get('Hospital', 0) >= HALT_APPROACH_FRAC * HALT_AREA):
                cap = min(cap, HALT_APPROACH_SPEED)
            if park_armed:
                near_marker = (marker_fwd_last is not None and t - marker_seen_t < 1.0
                               and marker_fwd_last <= PARK_SLOW_FWD)
                cap = min(cap, PARK_APPROACH_SPEED if near_marker else PARK_SEEK_SPEED)
            if t < START_CAP_S:
                cap = min(cap, START_CAP_SPEED)
            soft_start = (t_begin is not None and t - t_begin < START_SOFT_S)
            if soft_start:
                cap = min(cap, START_SOFT_SPEED)

            # ================= FOLLOW =================
            if state == 'FOLLOW':
                det = detect_lane(frame)
                last_det = det
                if (det.get('edge_gap') is not None and det['edge_gap'] < EDGE_WARN_FRAC
                        and t - edge_warn_t >= 0.5):
                    edge_warn_t = t
                    log(t, 'EDGE: centreline only %.2f lane widths from the yellow edge '
                           '(curve %.0f, steer %.2f, speed cap %.2f)'
                        % (det['edge_gap'], det['curve'], _last_delta, cap))
                if halt_pending and not halt_done:
                    state = 'HALT'
                    halt_cmd_t, halt_rest_t, still_frames = t, None, 0
                    prev_gray = None
                    log(t, 'HALT: stop commanded (Hospital sign area %d)' % areas.get('Hospital', 0))
                else:
                    obs = safe_obstacle(frame)
                    strict_hit = (obs["area"] >= OBSTACLE_TRIGGER_AREA and
                                  obstacle_in_own_lane(obs, frame.shape))
                    early_hit = False
                    if (not strict_hit and obs["present"] and obs["area"] >= EARLY_OBS_AREA
                            and obs["by"] >= EARLY_OBS_MIN_BY * frame.shape[0]
                            and obstacle_in_own_lane(obs, frame.shape, tol=EARLY_OBS_TOL)):
                        early_hit = (obstacle_side_local(frame, obs, _last_white_right) is True)
                    in_lane = (t - lc_end_t >= LC_COOLDOWN and (strict_hit or early_hit))
                    if in_lane:
                        lc_reason = 'strict' if strict_hit else 'EARLY'
                    if DEBUG and frames % 10 == 0 and obs["present"]:
                        log(t, 'obstacle area=%d base=(%d,%d) in_lane=%s'
                            % (obs["area"], obs["bx"], obs["by"], in_lane))
                    last_obs = 'obs area=%d bx=%d by=%d in_lane=%s' % (obs["area"], obs["bx"], obs["by"], in_lane)
                    obstacle_streak = obstacle_streak + 1 if in_lane else 0
                    if obstacle_streak >= 2 and _last_white_right is not None:
                        state = 'LANE_CHANGE'
                        _force_white_right = None
                        lc_t0 = t
                        lc_start_side = _last_white_right
                        lc_dir = 1.0 if _last_white_right else -1.0
                        lc_offset_px = 2.0 * _half_est.get(
                            det["w"], _HALF_LANE * det["w"] / _BASE_W)
                        obstacle_streak = 0
                        log(t, 'LANE_CHANGE: obstacle in lane (area %d, base row %d, %s test)'
                            % (obs["area"], obs["by"], lc_reason))
                    # Parking armed: keep following the lane (and dodging any
                    # obstacle above) until the bay marker comes into view.
                    if state == 'FOLLOW' and halt_done:
                        wrong_lane_streak = wrong_lane_streak + 1 if _last_white_right != start_white_right else 0
                        if RETURN_TO_BAY_LANE and _last_white_right != start_white_right and wrong_lane_streak >= 10:
                            # Parking only works from the lane next to the bay (the
                            # lane we started in): get back into it before the bay.
                            if t - lc_end_t >= LC_COOLDOWN:
                                state = 'LANE_CHANGE'
                                _force_white_right = None
                                lc_t0 = t
                                lc_start_side = _last_white_right
                                lc_dir = 1.0 if _last_white_right else -1.0
                                lc_offset_px = 2.0 * _half_est.get(
                                    det["w"], _HALF_LANE * det["w"] / _BASE_W)
                                log(t, 'LANE_CHANGE: back to the bay lane for parking')
                        else:
                            corners = find_marker(detector, frame, TARGET_ID)
                            if corners is not None:
                                try:
                                    # While lane-following the car is lined up with the road, and the bay (and
                                    # the marker's normal) run along the road. So the heading is 0 by construction.
                                    # Left alone, the estimator integrated the lane-following steering and followed
                                    # the marker's yaw, which is biased when it is seen from the side: it read -0.34
                                    # at the handover (-0.70 later), so the parking routine thought the car was already
                                    # turned toward the bay, steered ~0 and stopped on the ROAD beside the bay.
                                    estimator.heading = 0.0
                                    pose0 = estimator.update(corners, 0.0)
                                    estimator.heading = 0.0
                                except Exception:
                                    pose0 = None
                                if pose0 is not None:
                                    marker_fwd_last, marker_seen_t = pose0['forward'], t
                                    last_obs = ('marker lat=%.2f fwd=%.2f head=%.2f'
                                                % (pose0['lateral'], pose0['forward'],
                                                   pose0['heading']))
                                    on_road = (det['center_x'] != -1
                                               and abs(det.get('curve', 0.0)) <= PARK_LANE_CURVE_MAX)
                                    rho = math.hypot(pose0['forward'], pose0['lateral'])
                                    if (not park_armed and rho <= PARK_ARM_RHO and on_road
                                            and abs(pose0['lateral']) <= PARK_LAT_MAX):
                                        park_armed = True
                                        log(t, 'Parking armed: marker %.2f m away (lat %.2f fwd %.2f) - on the final straight'
                                            % (rho, pose0['lateral'], pose0['forward']))
                                    ready = ((rho <= PARK_START_RHO and on_road
                                              and abs(pose0['lateral']) <= PARK_LAT_MAX)
                                             or (0.0 <= pose0['forward'] <= PARK_FALLBACK_FWD
                                                 and abs(pose0['lateral']) <= PARK_FALLBACK_LAT))
                                    if ready and not PARKING_ENABLED:
                                        drive(sim, handles, 0.0, 0.0, 0.0)
                                        state = 'DONE'
                                        log(t, 'DONE: reached the bay (marker %.2f m away), parking disabled - stopping and exiting' % rho)
                                        break
                                    if ready:
                                        reset_parking()
                                        park_steering = _last_delta
                                        state = 'PARK'
                                        log(t, 'PARK: marker %.2f m away, lat=%.2f fwd=%.2f head=%.2f -> parking'
                                            % (rho, pose0['lateral'], pose0['forward'], pose0['heading']))
                if DEBUG and frames % 10 == 0:
                    log(t, 'lane: centre_x=%s lane=%s curve=%.1f steer=%.3f cap=%.2f'
                        % (det["center_x"], det["lane"], det["curve"], _last_delta, cap))
                if state == 'LANE_CHANGE' and pre_zone:
                    cap = min(cap, ZONE_SPEED)
                halt_approach = (HALT_AT_SECOND_SIGN and not halt_done and hosp2_armed
                                 and hosp2_seen_t is not None and t - hosp2_seen_t <= HALT_PURE_MAX_S
                                 and areas.get('Hospital', 0) >= 300)
                la, ra, sp = compute_control(det, cap, hold_cap=in_zone,
                                             assist=(state == 'FOLLOW'),
                                             pure=(state == 'FOLLOW' and (halt_approach or soft_start)),
                                             steer_cap=(START_SOFT_STEER if (soft_start and state == 'FOLLOW') else None))
                if state == 'FOLLOW' or state == 'LANE_CHANGE':
                    drive(sim, handles, la, ra, sp)

            # ================= HALT =================
            elif state == 'HALT':
                la, ra = ackermann_wheel_angles(_last_delta)
                g = _gray_small(frame)
                moved = prev_gray is None or float(np.mean(np.abs(g - prev_gray))) >= 0.4
                prev_gray = g
                # Hospital sign size in THIS frame (own measurement; the main loop's
                # sign tracker is not touched)
                hosp_now = max([d['area'] for d in safe_signs(frame)
                                if d['label'] == 'Hospital'], default=0)
                if adj_dir != 0:
                    # Stopped outside the target window: nudge slowly toward the aim point.
                    reached = ((adj_dir > 0 and hosp_now >= HALT_AREA_AIM) or
                               (adj_dir < 0 and 0 < hosp_now <= HALT_AREA_AIM))
                    if reached or t - adj_t0 > HALT_ADJUST_TIMEOUT:
                        drive(sim, handles, la, ra, 0.0)
                        log(t, 'HALT: nudge finished (Hospital sign area %d) -> re-checking rest' % hosp_now)
                        adj_dir = 0
                        halt_cmd_t, halt_rest_t, still_frames = t, None, 0
                        hosp_hist.clear()
                        prev_gray = None
                    else:
                        drive(sim, handles, la, ra, adj_dir * HALT_ADJUST_SPEED)
                else:
                    drive(sim, handles, la, ra, 0.0)
                    if halt_rest_t is None:
                        if moved:
                            still_frames = 0
                            hosp_hist.clear()
                        else:
                            still_frames += 1
                            if hosp_now > 0:
                                hosp_hist.append(hosp_now)
                                del hosp_hist[:-3]
                        if still_frames >= 3 or t - halt_cmd_t > 3.0:
                            a_rest = int(np.median(hosp_hist)) if len(hosp_hist) >= 2 else None
                            if (a_rest is not None and adj_count < HALT_ADJUST_MAX and
                                    (a_rest < HALT_AREA_LO or a_rest > HALT_AREA_HI)):
                                adj_count += 1
                                adj_dir = 1 if a_rest < HALT_AREA_LO else -1
                                adj_t0 = t
                                log(t, 'HALT: at rest but sign area %d is outside %d-%d -> nudge %s'
                                    % (a_rest, HALT_AREA_LO, HALT_AREA_HI,
                                       'forward' if adj_dir > 0 else 'back'))
                            else:
                                halt_rest_t = t
                                rest_gray, rest_area = g, a_rest
                                log(t, 'HALT: at rest, %.1f s hold starts (rest sign area %s)'
                                    % (HALT_SECONDS, a_rest))
                    if halt_rest_t is not None:
                        # Hold with a tight sim-time poll so the hold ends at HALT_SECONDS
                        # and not up to one slow camera frame late. Wheels stay at 0.
                        # Every HALT_CHECK_EVERY s the camera confirms the car has not
                        # moved; if it has, the hold is thrown away and redone.
                        target = halt_rest_t + HALT_SECONDS
                        next_check = halt_rest_t + HALT_CHECK_EVERY
                        now = sim.getSimulationTime()
                        moved_in_hold = False
                        while (now < target and
                               sim.getSimulationState() == sim.simulation_advancing_running):
                            if now >= next_check:
                                next_check = now + HALT_CHECK_EVERY
                                drive(sim, handles, la, ra, 0.0)
                                f2 = read_frame(sim, handles)
                                if f2 is not None and hold_restarts < HALT_RESTART_MAX:
                                    a2 = max([d['area'] for d in safe_signs(f2)
                                              if d['label'] == 'Hospital'], default=0)
                                    img_moved = float(np.mean(np.abs(_gray_small(f2) - rest_gray))) >= HALT_DRIFT_DIFF
                                    area_moved = (rest_area is not None and a2 > 0 and
                                                  abs(a2 - rest_area) > HALT_DRIFT_AREA)
                                    if img_moved or area_moved:
                                        moved_in_hold = True
                                        log(now, 'HALT: car moved during the hold (sign area %d, rest %s) -> redoing the hold'
                                            % (a2, rest_area))
                                        break
                            time.sleep(0.005)
                            now = sim.getSimulationTime()
                        if moved_in_hold:
                            hold_restarts += 1
                            halt_cmd_t, halt_rest_t, still_frames = now, None, 0
                            hosp_hist.clear()
                            prev_gray = None
                        else:
                            halt_done = True
                            halt_pending = False
                            state = 'FOLLOW'
                            log(now, 'HALT: done (held %.2f s since rest confirmed, rest sign area %s, nudges %d, restarts %d) -> resuming'
                                % (now - halt_rest_t, rest_area, adj_count, hold_restarts))

            # ================= LANE_CHANGE =================
            elif state == 'LANE_CHANGE':
                det = detect_lane(frame)
                last_det = det
                flipped = (_last_white_right is not None and
                           _last_white_right != lc_start_side)
                if flipped:
                    state = 'FOLLOW'
                    _force_white_right = _last_white_right
                    lc_end_t = t
                    log(t, 'LANE_CHANGE: crossed the divider, now in the %s lane'
                        % det["lane"])
                    la, ra, sp = compute_control(det, min(cap, LANE_CHANGE_SPEED))
                elif t - lc_t0 > LANE_CHANGE_TIMEOUT:
                    state = 'FOLLOW'
                    _force_white_right = _last_white_right
                    lc_end_t = t
                    log(t, 'LANE_CHANGE: TIMEOUT, giving up')
                    la, ra, sp = compute_control(det, cap)
                else:
                    ramp = min(1.0, (t - lc_t0) / LANE_CHANGE_RAMP)
                    la, ra, sp = compute_control(
                        det, min(cap, LANE_CHANGE_SPEED),
                        center_offset=lc_dir * lc_offset_px * ramp)
                drive(sim, handles, la, ra, sp)

            # ================= PARK =================
            if state == 'PARK':
                corners = find_marker(detector, frame, TARGET_ID)
                try:
                    pose = estimator.update(corners, park_steering)
                except Exception:
                    pose = None
                steering, speed, parked = parking_manoeuvre(pose)
                if pose is None:
                    last_obs = 'park marker LOST steer=%.2f speed=%.2f' % (steering, speed)
                else:
                    last_obs = ('park lat=%.3f head=%.3f fwd=%.3f steer=%.2f speed=%.2f'
                                % (pose['lateral'], pose['heading'], pose['forward'],
                                   steering, speed))
                if DEBUG and frames % 3 == 0:
                    if pose is None:
                        log(t, 'PARK: marker NOT seen  steer=%.2f speed=%.2f' % (steering, speed))
                    else:
                        log(t, 'PARK: lat=%.3f head=%.3f fwd=%.3f steer=%.2f speed=%.2f'
                            % (pose['lateral'], pose['heading'], pose['forward'],
                               steering, speed))
                if parked:
                    # The run is timed until this script EXITS, so stop and leave.
                    drive(sim, handles, 0.0, 0.0, 0.0)
                    state = 'DONE'
                    log(t, 'DONE: parked and at rest - exiting' + (' (final marker pose: lat %.3f head %.3f fwd %.3f)' % (pose['lateral'], pose['heading'], pose['forward']) if pose is not None else ' (marker out of view; last pose: lat %.3f fwd %.3f)' % (_S['lat'] or 0.0, _S['fwd'] or 0.0)))
                    break
                else:
                    park_steering = float(np.clip(
                        steering, -PARK_STEER_LIMIT, PARK_STEER_LIMIT))
                    la, ra = ackermann_wheel_angles(park_steering)
                    drive(sim, handles, la, ra, min(speed, PARK_DRIVE_SPEED))

            # ================= DONE =================
            elif state == 'DONE':
                drive(sim, handles, 0.0, 0.0, 0.0)
                time.sleep(0.02)

    except KeyboardInterrupt:
        print('\nInterrupted.')
    except Exception as err:
        print(f'Loop ended: {type(err).__name__}: {err}')
    finally:
        try:
            sim.setJointTargetVelocity(handles['motor_left'], 0.0)
            sim.setJointTargetVelocity(handles['motor_right'], 0.0)
        except Exception:
            pass

    print('\n===== TIMELINE (sim seconds) - paste this if the run is slow or goes wrong =====')
    for tt, mm in _TIMELINE:
        print('  %7.2f  %s' % (tt, mm))
    print('=================================================================================')
    print('SELF-CHECK (the code\'s own numbers; the portal is the judge)')
    print('  total sim time          : %.1f s  -> %+.1f s vs 3 min = %.1f marks lost (before x0.8)'
          % (last_t, last_t - 180.0, max(0.0, min(last_t, 300.0) - 180.0) * 0.5))
    print('  commanded speed > 3.0   : %.2f s  (each second costs 1 mark)' % chk_over_normal)
    print('  zone cap active (code)  : t=%s .. t=%s, max commanded speed in it %.2f rad/s, seconds above 1.2: %.2f'
          % ('-' if chk_zone_first is None else '%.1f' % chk_zone_first,
             '-' if chk_zone_last is None else '%.1f' % chk_zone_last, chk_zone_max, chk_over_zone))
    print(f'{frames} frames processed, final state {state}.')
    return 0


if __name__ == '__main__':
    sys.exit(main())