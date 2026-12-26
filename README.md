# niti-vahan-autonomous-driving-coppeliasim
Code from Team 4871's run at eYRC Niti Vahan. The car sees the road through a single camera, stops at the hospital, slows down in the school zone and goes around obstacles. Built with Python + OpenCV in CoppeliaSim.
# Niti Vahan – Autonomous Driving in CoppeliaSim

We're Team 4871. This is the code we wrote for the e-Yantra Robotics
Competition (eYRC) 2026-27, Niti Vahan theme: an autonomous car that drives a city
arena using its camera.

**Video of our final run:** https://youtu.be/-UKLrXJskp8?si=S8Dyv7DgnaqClTWA

## What the car does (Task 3)
- Follows the lane using a bird's-eye view of the road
- Recognises signs by colour and shape (Hospital, Speed 40, Parking)
- Halts for 5 seconds at the hospital pickup
- Stays under 1.2 rad/s through the Speed 40 zone
- Changes lane to get around three obstacles

## Result
Task 3A: 54.68 / 80 on the portal (halt 50/50, speed 20/20, no collisions).

## Built with
Python, OpenCV, NumPy, CoppeliaSim

## Running it
`task3.py` runs against the Task 3 arena in CoppeliaSim and needs the
eYRC setup (simulator scene and client library) that we haven't
included here.

## Credits
Built on the framework provided by e-Yantra, IIT Bombay. The lane,
halt, speed-zone and obstacle logic in `task3.py` was written and tuned
by our team through repeated test runs.

## Team
Riza Imran, Shambhavi Sinha, Kashvi Nayyar, Yashmita.
