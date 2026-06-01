#sonar 
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
# loading the dataset
sonar_data=pd.read_csv('sonar.csv',header=None)
# separating data and labels
print(sonar_data.head())
print(sonar_data.shape)
print(sonar_data.describe())#describe the  statistical measures of the data
print(sonar_data[60].value_counts())#count the number of values in the 60th column
print(sonar_data.groupby(60).mean())#group the data based on the 60th column and calculate the mean of each group
# separating data and labels
X=sonar_data.drop(columns=60)
Y=sonar_data[60]
print(X)
print(Y)
# splitting the data into training and testing data
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.1,stratify=Y,random_state=1)
print(X.shape,X_train.shape,X_test.shape)
# model training
model=LogisticRegression()
#training the logistic regression model with training 
model.fit(X_train,Y_train)
# model evaluation
Y_pred=model.predict(X_test)
accuracy=accuracy_score(Y_test,Y_pred)
print("Accuracy:",accuracy)
#making a predictive system
input_data=(0.0200,0.0371,0.0428,0.0207,0.0954,0.0986,0.1539,0.1601,0.3109,0.2111,0.1609,0.1582,0.2238,0.0645,0.0660,0.2273,0.3100,0.2999,0.5078,0.4797,0.5783,0.5071,0.4328,0.5550,0.6711,0.6415,0.7104,0.8080,0.6791,0.3857,0.1307,0.2604,0.5121,0.7547,0.8537,0.8507,0.6692,0.6097,0.4943,0.2744,0.0510,0.2834,0.2825,0.4256,0.2641,0.1386,0.1051,0.1343,0.0383,0.0324,0.0232,0.0027,0.0065,0.0159,0.0072,0.0167,0.0180,0.0084,0.0090,0.0032   )
# changing the input data to a numpy array
input_data_as_numpy_array=np.asarray(input_data)
# reshape the numpy array as we are predicting for one instance
input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)
prediction=model.predict(input_data_reshaped)
print(prediction)
if(prediction[0]=='R'):
    print("The object is a Rock")
else:    
    print("The object is a Mine")

