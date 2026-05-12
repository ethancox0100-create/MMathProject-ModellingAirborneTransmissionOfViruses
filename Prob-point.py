import numpy as np #import numpy as np, to enable numpy arrays and numpy meshgrid
import matplotlib.pyplot as plt #import matplotlib.pyplot as plt to plot graphs
from scipy.signal import convolve #import convolve function from scipy.signal library
from scipy.integrate import cumulative_trapezoid #import cumulative_trapezoid function from scipy.integration library to preform numerical integration

Mask = int(input('Is the infective individual wearing a mask? Type 0 for No, 1 for fabric masks, 2 for surgical masks, 3 for N95 masks:   '))
Break = int(input('How long should a break at the end be? Type how many minutes:   '))
Activity = int(input('What percentage of the activity should be talking? Type value between 0 and 100:   '))
MaskMandate = int(input('Are susceptible people wearing a mask? Type 0 for No, 1 for fabric masks, 2 for surgical masks, 3 for N95 masks:   '))
NextClass = int(input('Would you like to calculate the probability of infection for the next class? Type 0 for No, 1 for Yes:   '))
SuperSpreader = int(input('Would you like to model a super-spreader? Type 0 for No, 1 for Yes:   '))

MaskEffect = [1, 0.58, 0.43, 0.17]
BreakTime = Break*60
ExtraTime = [0,60*60][NextClass]

#Parameters values -- User inputs floats
time = 1 + NextClass #event duration, in hours
l = 8 #x-length (m)
w = 8 #y-length (m)
h = 3 #z-length (m)
x_o = 4 #x-coordinate of source
y_o = 4 #y-coordinate of source
v = 0.15 #air velocity (m/s) from left to right. 
if SuperSpreader == 0:
    R = 4.55*10**(-3)*MaskEffect[Mask]*(1+9*Activity/100) #aerosol generation rate (particles/s)
else:
    R = 9.92*10**(-2)*MaskEffect[Mask]*(1+9*Activity/100) #aerosol generation rate (particles/s)
p = 1.3*10**(-4) #breathing rate (m^3/s)
k = 3.46 #infectivity constant for dose-response model
d = 1.9*10**(-4) #deactivation rate (s^-1)
s = 1.1*10**(-4) #settling rate (s^-1)
delta_t = 1 #(s) time-steps
susmask = [1,0.79, 0.5, 0.06][MaskMandate] #effect of susceptible person wearing a mask

fig, (ax1,ax2) = plt.subplots(1,2)

for Pos in [0,1]:
    if Pos == 0:
        x = 5
        y = 4
    if Pos == 1:
        x = 8
        y = 8
    for Vent in [0,1,2,3]:
        if Vent == 0:
            Q = 0.000033
            K = 0.00088
        if Vent == 1:
            Q = 0.0002
            K = 0.0053
        if Vent == 2:
            Q = 0.00083
            K = 0.022
        if Vent == 3:
            Q = 0.0017
            K = 0.044

        #time-axis
        t_end = 60*60*time #float: convert event duration to seconds
        n_t = int(t_end/delta_t) #int: calculate number of time steps
        t = np.linspace(delta_t,t_end,n_t) #define numpy array for time axis

        #initialize source function with numpy array of same size as time axis. S is a constant function, so every element is the same level
        #S is multiplied by delta_t to discretize the function.
        S = delta_t * np.full(len(t), R)

        #This sets certain values in the S array to 0 to represent the infected person leaving the room for those periods of time, specifically the last 10 minutes of each hour
        for hour in range(time):
            for n in range(BreakTime):
                S[len(t)-hour*60*60-n-1]=0

        #This sets S to zero for the extra time the next class is in the room
        if NextClass==1:
            for n in range(ExtraTime):
                S[len(t)-n-1]=0

        #Define the impulse function
        #I_y is a numpy array of size len(t) -- representing an approximation of the sum of y-exponentials in the impulse function.
        #For value in t, calculate I_y = Sum [ exp(-(y-y_o+2nw)**2)/(4Kt) + exp(-(y+y_o+2nw)**2)/(4Kt) ]
        I_y = np.exp(-((y-y_o)**2)/(4*K*t)) + np.exp(-((y+y_o)**2)/(4*K*t))
        for n in range(1,4):
            I_y += np.exp(-((y-y_o - 2*n*w)**2)/(4*K*t)) + np.exp(-((y+y_o + 2*n*w)**2)/(4*K*t))
            I_y += np.exp(-((y-y_o + 2*n*w)**2)/(4*K*t)) + np.exp(-((y+y_o - 2*n*w)**2)/(4*K*t))
        #I_x is a numpy array of size len(t) -- representing an approximation of the sum of x-exponentials in the impulse function.
        #For each value of t, calculate the corresponding I_x = Sum [ exp(-(x-x_o+2nl)**2)/(4Kt) + exp(-(x+x_o+2nl)**2)/(4Kt) ]
        I_x = np.exp(-((x-x_o-v*t)**2)/(4*K*t)) + np.exp(-((x+x_o+v*t)**2)/(4*K*t))
        m = int(v*3600/(2*l) *time) #Calculates m, the number of times the particles travel around the recirculation loop
        for n in range(1,m+1):
            I_x += np.exp(-((x-x_o -v*t + 2*n*l)**2)/(4*K*t)) + np.exp(-((x+x_o+v*t - 2*n*l)**2)/(4*K*t))
            I_x += np.exp(-((x-x_o -v*t - 2*n*l)**2)/(4*K*t)) + np.exp(-((x+x_o+v*t + 2*n*l)**2)/(4*K*t))
        
        sinks = np.exp(-(Q+d+s)*t)  #numpy array of size len(t). Calculates the effect of ventilation, deactivation and settling sinks

        I = 1/(4*np.pi*K*t) * I_y * I_x * sinks #Impulse function at (x,y) - numpy array of size len(t)

        #use Scipy Convolve function for S and I to calculate the C at (x,y)
        C = convolve(S,I)[0:len(t)] / (h/2)
        #use Scipy cumulative_trapezoid function to calculate the dose (array of len(t)-1) at (x,y)
        for hour in range(time):    
            for n in range(BreakTime):
                C[len(t)-ExtraTime-hour*60*60-n-1]=0 #reduces C to 0 for time the susceptible people are on break
        if NextClass == 1:
            dose = p * cumulative_trapezoid(C[range(len(t)-ExtraTime, len(t)-BreakTime)],t[range(len(t)-ExtraTime, len(t)-BreakTime)]) * susmask
            t = np.linspace(delta_t,ExtraTime-BreakTime,ExtraTime-BreakTime)/60 #convert time-axis to minutes for plotting of graph
        else:
            dose = p * cumulative_trapezoid(C,t) * susmask
            t = t/60 #convert time-axis to minutes for plotting of graph
        P = 1 - np.exp(-dose * k)
        
        print('Line done')

        #P = P * 100 #convert probability to percent for plotting of graph
        #Uses Matplotlib.pyplot to produce a line graph P vs t[1:]
        if Pos == 0:
            if Vent == 0:
                ax1.plot(t[1:],P, linestyle='--', color='r')
            if Vent == 1:
                ax1.plot(t[1:],P, linestyle='-', color='orange')
            if Vent == 2:
                ax1.plot(t[1:],P, linestyle='-.', color='g')
            if Vent == 3:
                ax1.plot(t[1:],P, linestyle=':', color='b')
        if Pos == 1:
            if Vent == 0:
                ax2.plot(t[1:],P, linestyle='--', color='r')
            if Vent == 1:
                ax2.plot(t[1:],P, linestyle='-', color='orange')
            if Vent == 2:
                ax2.plot(t[1:],P, linestyle='-.', color='g')
            if Vent == 3:
                ax2.plot(t[1:],P, linestyle=':', color='b')

#Change axis fontsize to 12
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
#label axes
ax1.set_title("(a) Point (5,4)")
ax2.set_title("(b) Point (8,8)")
ax1.set(xlabel="Time (min)", ylabel="Probability")
ax2.set(xlabel="Time (min)", ylabel="Probability")
ax1.autoscale(enable=True, axis='both', tight=True)
ax2.autoscale(enable=True, axis='both', tight=True)

plt.suptitle(input("Title this plot:  "))
plt.show()
