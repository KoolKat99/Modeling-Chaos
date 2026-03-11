import joblib
import predictions
from lorenz_data import euler_lorenz, create_training_and_testing



def main():

    
    y_test, _ = euler_lorenz(init_step=100000,steps=500)
    

    file_name = "model_randomforest.joblib"
    model = joblib.load(file_name)
    print("finished loading model")


    #states = predictions.rollout(model, initial_state, len(y_test))
    states = predictions.predict_lorenz_under_rmse_short_term(model, y_test, "Random Forest")
    #print(len(states),len(states[0]),len(states[0][0]))

    predictions.plot_3d_predictions_vs_actual(states, y_test, "Random Forest")



if __name__ == '__main__':
    main()



