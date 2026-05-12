import numpy as np #import numpy as np, to enable numpy arrays and numpy meshgrid
import matplotlib.pyplot as plt #import matplotlib.pyplot as plt to plot graphs
from scipy.signal import convolve #import convolve function from scipy.signal library
from scipy.integrate import cumulative_trapezoid #import cumulative_trapezoid function from scipy.integration library to preform numerical integration

Mask = int(input('Should masks be enforced? Type 0 for No, 1 for 50% masks, 2 for 95% masks:   '))
Break = int(input('How long should a break at the end be? Type how many minutes:   '))
Activity = int(input('What percentage of the activity should be talking? Type value between 0 and 100:   '))
SuperSpreader = int(input('Would you like to model a super-spreader? Type 0 for No, 1 for Yes:   '))

MaskEffect = [1, 0.5, 0.05]
BreakTime = Break*60

#Parameters values -- User inputs floats
time = 4 #event duration, in hours
l = 8 #8 #x-length (m)
w = 8 #8 #y-length (m)
h = 3 #z-length (m)
x_o = 4 #x-coordinate of source
y_o = 4	 #y-coordinate of source
if SuperSpreader == 0:
    R = 4.55*10**(-3)*MaskEffect[Mask]*(1+9*Activity/100) #aerosol generation rate (particles/s)
else:
    R = 9.92*10**(-2)*MaskEffect[Mask]*(1+9*Activity/100) #aerosol generation rate (particles/s)
v = 0.15 #air velocity (m/s) from left to right. 
p = 1.3*10**(-4) #breathing rate (m^3/s)
k = 3.46 #infectivity constant for dose-response model
d = 1.9*10**(-4) #deactivation rate (s^-1)
s = 1.1*10**(-4) #settling rate (s^-1)
delta_x = 0.1 #(m) mesh-size
delta_t = 1 #(s) time-steps

Subplots = [[0,0],[0,1],[1,0],[1,1]]
fig,ax = plt.subplots(2,2)
Titles = ['Very Poor Ventilation', 'Poor Ventilation','ASHRAE Recommended Ventilation', 'Better than ASHRAE Rec. Ventilation']

#set up mesh
n_x = int(l / delta_x) + 1 #int: calculate number of x-steps
n_y = int(w / delta_x) + 1 #int:calculate number of y-steps
x = np.linspace(0,l,n_x) #define numpy array for x-axis
y = np.linspace(0,w,n_y) #define numpy array for y-axis
X,Y = np.meshgrid(x,y) #define numpy meshgrid for X,Y

#time-axis
t_end = 60*60*time  #float: convert event duration to seconds
n_t = int(t_end/delta_t) #int: calculate number of time steps
t = np.linspace(delta_t,t_end,n_t) #define numpy array for time axis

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

    #initialise C and P arrays
    C = np.empty([len(x)*len(y),len(t)])
    P = np.empty([len(x)*len(y),len(t)-1])
    #initialise avg_P and avg_C arrays
    avg_P = np.zeros(len(t)-1)
    avg_C = np.zeros(len(t))

    #initialize source function with numpy array of same size as time axis. S is a constant function, so every element is the same level
    #S is multiplied by delta_t to discretize the function.
    S = delta_t * np.full(len(t), R)
    
    for hour in range(time):
        for n in range(BreakTime):
            S[len(t)-hour*60*60-n-1]=0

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
    m = int(v*3600/(2*l) *time) #Calculates m, the number of times the particles travel around the recirculation loop
    #For each value in x, calculate the corresponding I_x = Sum [ exp(-(x-x_o+2nl)**2)/(4Kt) + exp(-(x+x_o+2nl)**2)/(4Kt) ]
    for i in range(len(x)):
        I_x[i] = np.exp(-((x[i]-x_o-v*t)**2)/(4*K*t)) + np.exp(-((x[i]+x_o+v*t)**2)/(4*K*t))
        for n in range(1,m+1):
            I_x[i] += np.exp(-((x[i]-x_o -v*t + 2*n*l)**2)/(4*K*t)) + np.exp(-((x[i]+x_o+v*t - 2*n*l)**2)/(4*K*t))
            I_x[i] += np.exp(-((x[i]-x_o -v*t - 2*n*l)**2)/(4*K*t)) + np.exp(-((x[i]+x_o+v*t + 2*n*l)**2)/(4*K*t))

    sinks = np.exp(-(Q+d+s)*t) #numpy array of size len(t). For each value of t, calculate the effect of ventilation, deactivation and settling sinks = exp(-(Q+d+s)*t)

    n=0
    #For each mesh point (x,y), calculate the corresponding Impulse function, I [an array of size len(t)]. 
    #Then use Scipy Convolve function for S and I to calculate the C at (x,y)
    #Use cumulative_trapezoid function to calculate dose inhaled at (x.y)
    #Finally calculate P from dose inhaled at (x.y)
    for i in range(len(x)):
        for j in range(len(y)):
            I = 1/(4*np.pi*K*t) * I_y[j] * I_x[i] * sinks
            C[n] = convolve(S,I)[0:len(t)] / (h/2)
            dose = p * cumulative_trapezoid(C[n],t)
            P[n] = 1 - np.exp(-dose*k)
            n += 1

    #Sum P and C
    #Then find the average of P and C
    for i in range(len(t)-1):
        sum_P = 0
        sum_C = 0
        for n in range(len(x)*len(y)): 
            sum_P += P[n][i]
            sum_C += C[n][i+1]
        avg_P[i] = sum_P/(len(x)*len(y))
        avg_C[i+1] = sum_C/(len(x)*len(y))

    #Find the Probability from the average Concentration	
    P_avgC = 1 - np.exp(-p*cumulative_trapezoid(avg_C,t)*k)

    #Calculate Impulse function for worst point and best point, I_max and I_min
    #Note: needs user input to ensure that correct coordinate is inserted.
    #If correct coordinates are unknown, comment out this section.
    #Then calculates C, dose, and P for these points
    I_max = 1/(4*np.pi*K*t) *sinks* I_y[int(w/delta_x/2)] * I_x[int(l/delta_x/2 + 1/delta_x)]
    I_min = 1/(4*np.pi*K*t) * I_y[-1] * I_x[-1] * sinks
    C_max = convolve(S,I_max)[0:len(t)]  / (h/2)
    C_min = convolve(S,I_min)[0:len(t)]  / (h/2)
    dose_max = p*cumulative_trapezoid(C_max,t)
    dose_min = p*cumulative_trapezoid(C_min,t)
    P_max = 1 - np.exp(-dose_max*k)
    P_min = 1 - np.exp(-dose_min*k)

    Subplot = Subplots[Vent-1]
    t_plot = t/60 #convert time-axis to minutes for plotting of graph
    #Uses Matplotlib.pyplot to produce a line graph P vs t_plot
    ax[Subplot[0],Subplot[1]].set_title(Titles[Vent-1]) #title of subgraph
    ax[Subplot[0],Subplot[1]].plot(t_plot,avg_C,label='average Concentration',color='red',linestyle='solid',linewidth=2)
    ax[Subplot[0],Subplot[1]].plot(t_plot,C_max,label='max Concentration',color='red',linestyle='dotted',linewidth=2)
    ax[Subplot[0],Subplot[1]].plot(t_plot,C_min,label='min Concentration',color='red',linestyle='dotted',linewidth=2)
    ax[Subplot[0],Subplot[1]].set(xlabel="Time (min)", ylabel="Concentration (x $\mathcal{R}$ particles/m$^3$)")
    #Change axis fontsize to 12
    ax[Subplot[0],Subplot[1]].autoscale(enable=True, axis='both', tight=True)
    
#show graph
plt.show()
