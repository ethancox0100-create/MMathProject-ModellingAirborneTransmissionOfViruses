import numpy as np #import numpy as np, to enable numpy arrays and numpy meshgrid
import matplotlib.pyplot as plt #import matplotlib.pyplot as plt to plot graphs
from scipy.signal import convolve #import convolve function from scipy.signal library
from scipy.integrate import trapezoid as trapz #import trapezoid function from scipy.integrate for numerical integration

Break = int(input('How long should a break at the end be? Type how many minutes:   '))
Activity = int(input('What percentage of the activity should be talking? Type value between 0 and 100:   '))
NextClass = int(input('Would you like to calculate the probability of infection for the next class? Type 0 for No, 1 for Yes:   '))
Vent = int(input('What ventilation type is being used? Type 0 for Very Poor, 1 for Poor, 2 for ASHRAE rec., and 3 for Better than ASHRAE rec.:   '))
SusOrInf = int(input('Who is wearing a mask? Type 0 for both, 1 for susceptible, 2 for infective:   '))
SuperSpreader = int(input('Would you like to model a super-spreader? Type 0 for No, 1 for Yes:   '))

BreakTime = Break*60
ExtraTime = [0,60*60][NextClass]

##Parameters values -- User inputs floats
time = 1 + NextClass #event duration, in hours
l = 8 #x-length (m)
w = 8 #y-length (m)
h = 3 #z-length (m)
x_o = 4 #x-coordinate of source
y_o = 4 #y-coordinate of source
v = 0.15 #air velocity (m/s) from left to right. 
Q = [0.000033, 0.0002, 0.00083, 0.0017][Vent]
K = [0.00088, 0.0053, 0.022, 0.044][Vent]
p = 1.3*10**(-4) #breathing rate (m^3/s)
k = 3.46 #infectivity constant for dose-response model
d = 1.9*10**(-4) #deactivation rate (s^-1)
s = 1.1*10**(-4) #settling rate (s^-1)
delta_x = 0.05 #(m) mesh-size
delta_t = 1 #(s) time-steps

#initialises for plotting
fig,ax = plt.subplots(1,3)

#set up mesh
n_x = int(l / delta_x) + 1 #int: calculate number of x-steps
n_y = int(w / delta_x) + 1 #int:calculate number of y-steps
x = np.linspace(0,l,n_x) #define numpy array for x-axis
y = np.linspace(0,w,n_y) #define numpy array for y-axis
X,Y = np.meshgrid(x,y) #define numpy meshgrid for X,Y
P = np.zeros_like(X) ##Initialise numpy array of same size as X for P (probability)

#time-axis
t_end = 60*60*time #float: convert event duration to seconds
n_t = int(t_end/delta_t) #int: calculate number of time steps
t = np.linspace(delta_t,t_end,n_t) #define numpy array for time axis

for Mask in [0,1,2]:
    if Mask==0:
        infmask = [0.58, 1, 0.58][SusOrInf]
        susmask = [0.79, 0.79, 1][SusOrInf]
    if Mask==1:
        infmask = [0.43, 1, 0.43][SusOrInf]
        susmask = [0.5, 0.5, 1][SusOrInf]
    if Mask==2:
        infmask = [0.17, 1, 0.17][SusOrInf]
        susmask = [0.06, 0.06, 1][SusOrInf]
 
    if SuperSpreader == 0:
        R = 4.55*10**(-3)*infmask*(1+9*Activity/100) #aerosol generation rate (particles/s)
    else:
        R = 9.92*10**(-2)*infmask*(1+9*Activity/100) #aerosol generation rate (particles/s)
    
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
    #I_y is an approximation of the sum of y-exponentials in the impulse function.
    #Initialise I_y as an array of size len(y) x len(t)
    I_y = [np.zeros_like(t)]
    for j in range(1,len(y)): I_y.append(np.zeros_like(t))
    #For each value in y, calculate the corresponding I_y = Sum [ exp(-(y-y_o+2nw)**2)/(4Kt) + exp(-(y+y_o+2nw)**2)/(4Kt) ]
    for j in range(len(y)):
        I_y[j] = np.exp(-((y[j]-y_o)**2)/(4*K*t)) + np.exp(-((y[j]+y_o)**2)/(4*K*t))
        for n in range(1,4):
            I_y[j] += np.exp(-((y[j]-y_o - 2*n*w)**2)/(4*K*t)) + np.exp(-((y[j]+y_o + 2*n*w)**2)/(4*K*t))
            I_y[j] += np.exp(-((y[j]-y_o + 2*n*w)**2)/(4*K*t)) + np.exp(-((y[j]+y_o - 2*n*w)**2)/(4*K*t))

    #I_x is an approximation of the sum of x-exponentials in the impulse function
    #Initiate I_x as an array of size len(x) x len(t)
    I_x = [np.zeros_like(t)]
    for i in range(1,len(x)): I_x.append(np.zeros_like(t))
    m = int(v*3600/(2*l) *time)  #Calculates m, the number of times the particles travel around the recirculation loop
    #For each value in x, calculate the corresponding I_x = Sum [ exp(-(x-x_o+2nl)**2)/(4Kt) + exp(-(x+x_o+2nl)**2)/(4Kt) ]
    for i in range(len(x)):
        I_x[i] = np.exp(-((x[i]-x_o-v*t)**2)/(4*K*t)) + np.exp(-((x[i]+x_o+v*t)**2)/(4*K*t))
        for n in range(1,m+1):
            I_x[i] += np.exp(-((x[i]-x_o -v*t + 2*n*l)**2)/(4*K*t)) + np.exp(-((x[i]+x_o+v*t - 2*n*l)**2)/(4*K*t))
            I_x[i] += np.exp(-((x[i]-x_o -v*t - 2*n*l)**2)/(4*K*t)) + np.exp(-((x[i]+x_o+v*t + 2*n*l)**2)/(4*K*t))
            
    sinks = np.exp(-(Q+d+s)*t) ##numpy array of size len(t). For each value of t, calculate the effect of ventilation, deactivation and settling sinks = exp(-(Q+d+s)*t)

    #For each mesh point (x,y), calculate the corresponding Impulse function, I [an array of size len(t)]. 
    #Then use Scipy Convolve function for S and I to calculate the C at (x,y)
    #Use trapz function to calculate dose inhaled at (x.y)
    #Finally calculate P from dose inhaled at (x.y)
    for i in range(len(x)):
        for j in range(len(y)):
            I = 1/(4*np.pi*K*t) * I_y[j] * I_x[i] * sinks
            C = convolve(S,I)[0:len(t)] / (h/2)
            #calculate the dose inhaled
            for hour in range(time):    
                for n in range(BreakTime):
                    C[len(t)-ExtraTime-hour-n-1]=0 #reduces C to 0 for time the susceptible people are on break
            if NextClass == 1:
                dose = p * trapz(C[range(len(t)-ExtraTime, len(t)-BreakTime)],t[range(len(t)-ExtraTime, len(t)-BreakTime)]) * susmask
            else:
                dose = p * trapz(C,t) * susmask
            #calculate the probability
            P[j][i] = (1 - np.exp(-dose*k))

    #Uses Matplotlib.pyplot to produce a black and white contour plot of X,Y,P

    Titles = ['Fabric Mask','Surgical Mask', 'N95 Mask']
    cp = ax[Mask].contour(X,Y,P,colors='black',levels=7) 
    ax[Mask].set_title(Titles[Mask]) #title of subgraph
    #Forces the graph produced to be in the shape of a square
    plt.axis('square') #comment this line out if the room is not square
    ax[Mask].tick_params(axis='both',labelsize=12) #changes the axis font size to 12
    plt.clabel(cp,fontsize=12, fmt='%1.3f',colors='black') #Change the contour labels to floats of 1 decimal place with fontsize 12
    #uncomment the following line for the inclusion of the curly R
    #plt.clabel(cp,fontsize=12, fmt=r'%1.1f $\mathcal{R}$',colors='black')

ax[0].set_aspect('equal', adjustable='box')
ax[1].set_aspect('equal', adjustable='box')
ax[2].set_aspect('equal', adjustable='box')
#plt.title('Very Poor Ventilation')
plt.show() #shows graph