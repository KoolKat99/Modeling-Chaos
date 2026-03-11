# model_knn.py
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from lorenz_data import euler_lorenz, create_dataset, create_training_and_testing
import predictions
import joblib


#THIS MODEL IS HORRIBLE FOR PREDICTION AS ITS O(n_train x n_features) per point
"""
K-Nearest Neighbors (KNN)

Type: Instance-based, lazy learning, regression or classification.

Core idea: Predict based on K closest points in training data.

How it works:
1. Store all training data.
2. For a new point:
   - Compute distance (usually Euclidean) to all training points.
   - Select K closest neighbors.
   - Regression: Average their target values.
   - Classification: Majority vote of their classes.

Characteristics:
- Lazy learner: no training phase; all computation at prediction.
- Memory-heavy: stores all training data.
- Slow for large datasets.
- Sensitive to feature scaling; normalization helps.

----------------------------------------------------
"""




"""
KNN for Regression Explained

1. The idea of KNN
------------------
K-Nearest Neighbors (KNN) is a memory-based, non-parametric method:

- You don't build a model in the traditional sense.
- You store all your training data.
- To make a prediction, KNN looks at the closest training points to your input and averages (regression) or votes (classification) their outputs.

2. Fitting KNN
--------------
model.fit(X_train, y_train)

- Nothing fancy happens. KNN just remembers X_train and y_train.
- No coefficients, no trees (unless you explicitly choose a KDTree/BallTree), no learning. Very fast.

3. Making a prediction
----------------------
Say you want to predict y_pred for a new input x_new.

1. Compute distances from x_new to every training point:

   d_i = distance(x_new, X_train[i])

   - Usually Euclidean distance:  
     distance = sqrt(sum((x_new[j] - x_train[i,j])^2 for j in features))
   - d = number of features.

2. Find the k closest points (n_neighbors = k).

3. Predict output:
   - Regression: average the target values of those k points:
     y_pred = sum(y_neighbor[i] for i in k_neighbors) / k
   - Classification: majority vote of their labels.

4. Multi-step / iterated prediction
-----------------------------------
For iterated prediction, e.g., rollout in Lorenz:

state = model.predict(state.reshape(1, -1))[0]
states.append(state)

- First step: prediction is usually accurate if the state is close to training data.
- Next step: feed the predicted state back into the model.
- Small errors accumulate quickly → RMSE grows fast.

5. Why KNN is slow
------------------
- For each new input, KNN computes the distance to every training point.
- With n_train = 100 million, 1 prediction = 100 million distance computations.
- n_jobs=-1 parallelizes over CPU cores, but memory bandwidth often becomes the bottleneck.

Summary
-------
- Fit: store data.
- Predict: find closest points → average outputs.
- Iterated prediction: errors grow fast.
- Slow: prediction is O(n_train x n_features) per point.

"""

def main():
   data, _ = euler_lorenz(steps=100000)
   X, y = create_dataset(data)

   
   percent_train = 0.99
   X_train, X_test, y_train, y_test = create_training_and_testing(data, percent_train)


   model = KNeighborsRegressor(n_neighbors=15, n_jobs=-1)
   model.fit(X_train, y_train)



   states = predictions.predict_lorenz_under_rmse_short_term(model, y_test, "K Neighboor Regressor", error=1.0)

   predictions.plot_3d_predictions_vs_actual(states, y_test, "K Neighboor Regressor")


   # Save the model to a file
   joblib.dump(model, "model_knn.joblib")



   # preds = model.predict(X_test)
   # np.save("knn_predictions.npy", preds)
   # print("kNN prediction saved.")

if __name__ == "__main__":
    main()






#With 100 million data points we get this
"""
rmse 0 = 0.0
rmse 1 = 0.000765028257305833
rmse 2 = 0.0012175701621732161
rmse 3 = 0.0017232174525580847
rmse 4 = 0.002340838961901864
rmse 5 = 0.002906693772741377
rmse 6 = 0.003230317956376358
rmse 7 = 0.003113290255781816
rmse 8 = 0.003008103620134058
rmse 9 = 0.0031324863910850466
rmse 10 = 0.003050503533748908
rmse 11 = 0.0029796215054152296
rmse 12 = 0.00291931225250361
rmse 13 = 0.002869227978915301
rmse 14 = 0.0028292315910021367
rmse 15 = 0.002799410967068426
rmse 16 = 0.002780080609921306
rmse 17 = 0.002771773737684924
rmse 18 = 0.0027116637033235856
rmse 19 = 0.002756734841684094
rmse 20 = 0.0028168169143212483
rmse 21 = 0.0032712040471009995
rmse 22 = 0.0037722476993768523
rmse 23 = 0.003930757148606245
rmse 24 = 0.004522284249057812
rmse 25 = 0.004739421679532743
rmse 26 = 0.004989105996047909
rmse 27 = 0.005273672641917308
rmse 28 = 0.006261016562438807
rmse 29 = 0.00725316315252853
rmse 30 = 0.007736486202499882
rmse 31 = 0.008276876173674298
rmse 32 = 0.008878703752402661
rmse 33 = 0.009546790877402794
rmse 34 = 0.010286459822908045
rmse 35 = 0.011589686892934702
rmse 36 = 0.013318242628206151
rmse 37 = 0.01519520520439353
rmse 38 = 0.016947468476337095
rmse 39 = 0.019255880205290243
rmse 40 = 0.021444336883124304
rmse 41 = 0.023332644879349634
rmse 42 = 0.025588823489350446
rmse 43 = 0.028131761009861388
rmse 44 = 0.030700560183911277
rmse 45 = 0.03337430014320723
rmse 46 = 0.036226977339068746
rmse 47 = 0.03941291962585534
rmse 48 = 0.04259644083761376
rmse 49 = 0.04573348767685453
rmse 50 = 0.049714070006092556
rmse 51 = 0.05399797178160435
rmse 52 = 0.05916021777933227
rmse 53 = 0.06407267160386174
rmse 54 = 0.06869364561353336
rmse 55 = 0.07407116610438648
rmse 56 = 0.0796551786605858
rmse 57 = 0.0861637666658747
rmse 58 = 0.09199252725788455
rmse 59 = 0.09779086979711563
rmse 60 = 0.10414987032008792
rmse 61 = 0.11014266786418364
rmse 62 = 0.11508426880794013
rmse 63 = 0.119464998463386
rmse 64 = 0.1233275161470566
rmse 65 = 0.1263133598268082
rmse 66 = 0.12850628873939704
rmse 67 = 0.12992054767931904
rmse 68 = 0.13060727954351167
rmse 69 = 0.13195944530629886
rmse 70 = 0.1320656352429426
rmse 71 = 0.1307912900491465
rmse 72 = 0.12877351457545802
rmse 73 = 0.12682448494303045
rmse 74 = 0.12298592965348022
rmse 75 = 0.11816759513662199
rmse 76 = 0.11242930764912709
rmse 77 = 0.10591870414289269
rmse 78 = 0.09884719487545926
rmse 79 = 0.09145563826819773
rmse 80 = 0.08398158164184673
rmse 81 = 0.07629617235757323
rmse 82 = 0.06864121155777382
rmse 83 = 0.062076291823853574
rmse 84 = 0.05525494860835646
rmse 85 = 0.04977691871973868
rmse 86 = 0.04484515955382192
rmse 87 = 0.040026965500934986
rmse 88 = 0.03618147476636499
rmse 89 = 0.032823498948319554
rmse 90 = 0.029649015182583678
rmse 91 = 0.027229310829959594
rmse 92 = 0.025164767539740576
rmse 93 = 0.023357813988054872
rmse 94 = 0.02282199523437846
rmse 95 = 0.021945331927152652
rmse 96 = 0.021212830565319415
rmse 97 = 0.02024689970088592
rmse 98 = 0.019398405490232546
rmse 99 = 0.018998471408002454
"""