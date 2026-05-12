# Modelling-Airborne-Transmission
Implements the airborne transmission model in Lau et al. 2021 (see https://arxiv.org/abs/2012.12267). The code here will calculate the concentration of infectious particles,  infection risk and Time to Probable Infection (TTPI) in a room with recirculating flow.
The adaptations have been made to model measles. There is also capability to allow for fabric, surgical and N95 masks, to check the infection probability of those in the room for an hour after the infective individual, for taking breaks at each hour, for the radially-averaged concentration and infection probability, and for modelling super-spreaders.

Based on the code by Lau et al.

The code requires the installation of the following python libraries:

(a) Numpy

(b) Scipy

(c) Matplotlib


To use the code: 

(1) Download the repository. 

(2) Edit the required .py file to change the parameters to your desired values. 

(3) Run the .py file, inputing certain parameters as prompted.


Specific files:

C-contour.py: produces a contour plot for the concentration in a room at a chosen time.

C-point.py: For a chosen point in the room, produces a concentration versus time graph.

C-avgdistance.py: Produces a graph of radially-averaged concentration versus distance.

Prob-contour.py: produces contour plot for different ventilation settings for the probability of infection in a room at a chosen time.

Prob-contour-mask.py: Produces contour plots for different mask values for the probability of infection in a room at a chosen time.

Prob-point.py: For a chosen point in the room, produces probability versus time graphs for different ventilation settings.

Prob-point-mask.py: For a chosen point in the room, produces probability versus time graph for different mask values.

avg-Prob.py: Plots the spatially-average probability of infection in a room versus time.

Prob-avgdistance.py: Produces a graph of radially-averaged probability of infection versus distance.

TTPI-contour.py: produces a contour plot for the Time to Probable Infection (TTPI) in a room.

TTPI-vs-lambda.py: For a chosen point in the room, produces a TTPI versus Air exchange rate graph. 

TTPI-vs-R.py: For a chosen point in the room, produces a log-log plot of TTPI versus R (the particle emission rate). 


Contact information: ethan.cox0100@gmail.com
