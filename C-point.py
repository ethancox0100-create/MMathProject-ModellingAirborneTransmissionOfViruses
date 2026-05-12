import numpy as np #import numpy as np, to enable numpy arrays and numpy meshgrid
import matplotlib.pyplot as plt #import matplotlib.pyplot as plt to plot graphs
from scipy.signal import convolve #import convolve function from scipy.signal library

Mask = int(input('Is the infective individual wearing a mask? Type 0 for No, 1 for fabric masks, 2 for surgical masks, 3 for N95 masks:   '))
Break = int(input('How long should a break at the end be? Type how many minutes:   '))
Activity = int(input('What percentage of the activity should be talking? Type value between 0 and 100:   '))
SuperSpreader = int(input('Would you like to model a super-spreader? Type 0 for No, 1 for Yes:   '))

MaskEffect = [1, 0.58, 0.43, 0.17]
BreakTime = Break*60

#Parameters values -- User inputs floats
time = 4 #in hours
x = 4
y = 5
l = 8 #x-length (m)
w = 8 #y-length (m)
h = 3 #z-length (m)
x_o = 4 #x-coordinate of source
y_o = 4 #y-coordinate of source
if SuperSpreader == 0:
    R = 4.55*10**(-3)*MaskEffect[Mask]*(1+9*Activity/100) #aerosol generation rate (particles/s)
else:
    R = 9.92*10**(-2)*MaskEffect[Mask]*(1+9*Activity/100) #aerosol generation rate (particles/s)
v = 0.15 #air velocity (m/s)
d = 1.9*10**(-4) #deactivation rate (s^-1)
s = 1.1*10**(-4) #settling rate (s^-1)
delta_t = 1 #(s) time-steps

fig, (ax1,ax2) = plt.subplots(1,2) #initialises for plotting

for Position in [1,2]:
    if Position == 1:
        x = 5
        y = 4
    if Position == 2:
        x = 8
        y = 8
    for Vent in [1,2,3,4]:

        if Vent==1:
            Q = 0.000033
            K = 0.00088
        if Vent==2:
            Q = 0.0002
            K = 0.0053
        if Vent==3:
            Q = 0.00083
            K = 0.022
        if Vent==4:
            Q = 0.0017
            K = 0.044

        #time-axis
        t_end = 60*60*time #float: convert event duration to seconds
        n_t = int(t_end/delta_t) #int: calculate number of time steps
        t = np.linspace(delta_t,t_end,n_t) #define numpy array for time axis

        #initialize source function with numpy array of same size as time axis. S is a constant function, so every element is the same level
        #S is multiplied by delta_t to discretize the function.
        S = delta_t * np.full(len(t), R)
        
        for hour in range(time):
            for n in range(BreakTime):
                S[len(t)-hour*60*60-n-1]=0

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
        m = int(v*3600/(2*l) *time)  #Calculates m, the number of times the particles travel around the recirculation loop
        for n in range(1,m+1):
            I_x += np.exp(-((x-x_o -v*t + 2*n*l)**2)/(4*K*t)) + np.exp(-((x+x_o+v*t - 2*n*l)**2)/(4*K*t))
            I_x += np.exp(-((x-x_o -v*t - 2*n*l)**2)/(4*K*t)) + np.exp(-((x+x_o+v*t + 2*n*l)**2)/(4*K*t))
            
        sinks = np.exp(-(Q+d+s)*t)  #numpy array of size len(t). Calculates the effect of ventilation, deactivation and settling sinks
        I = 1/(4*np.pi*K*t) * I_y * I_x * sinks #Impulse function at (x,y)  - numpy array of size len(t)

        #use Scipy Convolve function for S and I to calculate the C at (x,y)
        C = np.convolve(S,I)[0:len(t)] / (h/2)

        t = t/60 #convert time-axis to minutes for plotting of graph
        #Uses Matplotlib.pyplot to produce a line graph C vs t
        lstyles = ['--', '-', '-.', ':']
        lcols = ['r', 'orange', 'g', 'b']
        Titles = ['Very Poor Ventilation', 'Poor Ventilation','ASHRAE Recommended Ventilation', 'Better than ASHRAE Rec. Ventilation']
        if Position == 1:
            ax1.plot(t,C, linestyle=lstyles[Vent-1], color=lcols[Vent-1])
        if Position == 2:
            ax2.plot(t,C, linestyle=lstyles[Vent-1], color=lcols[Vent-1])
        #Change axis fontsize to 12
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        #label axes


ax1.set_title("(a) Point (5,4)")
ax2.set_title("(b) Point (8,8)")   
ax1.set(xlabel="Time (min)", ylabel="Concentration (particles/m$^3$)")
ax2.set(xlabel="Time (min)", ylabel="Concentration (particles/m$^3$)")
ax1.autoscale(enable=True, axis='both', tight=True)
ax2.autoscale(enable=True, axis='both', tight=True)
#show graph
#fig.suptitle('Concentration of Viral Particles')
plt.show()
