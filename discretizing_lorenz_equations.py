import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


#A Lyapunov timescale is the amount of time it takes for a dynamical system to become effectively unpredictable due to chaos.
#lorenz system has a lyapunov timescale of 1.1
'''
This means that we want to train our data for around 0.5 change in time,
and then we want to test our data on the rest of the data, 

Or we could just train on as much data as possible, like from 0 to t = 1000 
'''



def lorenz_equation(x_0, y_0, z_0, delta_t=0.01, start=0, end=1.10):
    #take some random initial point then go from there
    
    t = np.linspace(start, end, int((end - start)/delta_t))


    x = np.zeros_like(t)
    y = np.zeros_like(t)
    z = np.zeros_like(t)

    x[0] = x_0
    y[0] = y_0
    z[0] = z_0


    for i in range(1, len(t)):
        x[i] = x[i-1] + delta_t * (10*(y[i-1]-x[i-1]))
        y[i] = y[i-1] + delta_t * (x[i-1]*(28-z[i-1]) - y[i-1])
        z[i] = z[i-1] + delta_t * (x[i-1]*y[i-1] - z[i-1]*8/3)

    return x,y,z





#what if we were to choose more random init positions and try this again, and then just graph all of them
def multiple_init_positions_variable_x(delta_t=0.01, start=0, end=1.10):
    """
    Docstring for multiple_init_positions_variable_x
    
    :param delta_t: Change in time variable
    :param start: at what time point do we start our lorenz equation
    :param end: at what time point do we end lorenz equation

    The point of this is to gather a ton of data surrounding the
    Lorenz equation so we can do further testing on it.
    """


    
    max_x = 1.0
    x_0 = -1.0
    x_matrix = []
    y_matrix = []
    z_matrix = []
    while x_0 <= max_x:


        x,y,z = lorenz_equation(x_0, 1, 1, delta_t=0.01, start=0, end=1.10)
        
        x_matrix = np.append(x_matrix, [x], axis = 1)
        y_matrix = np.append(y_matrix, [y], axis = 1)
        z_matrix = np.append(z_matrix, [z], axis = 1)


        x_0 += delta_t





#we need to apply your favorite machine learning method to predict the future position (xfuture , yfuture , zfuture )
"""
Clustering would be a bad method to do this since it would be hard to predict stuff,
essentially clustering is usefull for categorizing stuff not predicting stuff. NOOOOOO

Ensemble methods could be usefull are we are just adding a bunch of different model together. YESSSS

We dont want to do classification for the same reason we dont cluster. NOOOOOOO

Regression could be extremely usefull as we want to basically find a formula
that will guess our next data point which should be usefull with regression. YESSSSS

I dont really know a lot about SVMs but they seem more used for classifying so. NOOOOO

Tree based models could be used to try to make predictions, but might be hard
since we are looking for numerical values not binary output. MAYYYBBBEEEEE

Neighbors methods, would not work well as they don't have a good understanding
of the overall structure, they will basically just average all points for next one. NOOOOOOO

Neural Networks might be able to be used however im really not certain
"""





def main():


    end = 100
    x_1,y_1,z_1 = lorenz_equation(1,1,1, end=end)
    x_2,y_2,z_2 = lorenz_equation(1 + 1e-10,1.0,1.0, end=end)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')


    ax.plot(x_1,y_1,z_1, color='blue', lw=2)
    ax.plot(x_2,y_2,z_2, color='red', lw=2)


    """
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        ax.plot(y_test[:,0], y_test[:,1], y_test[:,2], alpha=0.5, label='True')
        ax.plot(states[:,0], states[:,1], states[:,2], alpha=0.5, label='Pred')
        plt.legend()
        plt.show()
    """


    # Labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    # Optional: rotate view
    ax.view_init(elev=30, azim=45)

    plt.show()

    

    #since we have a lyapunov timescale of 1.1 does this imply
    
    






if __name__ == '__main__':
    main()