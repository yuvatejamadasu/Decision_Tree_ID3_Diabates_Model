
'''
in this file we create a model in a decision tree algorithm by using the cash_note_fake_real dataset
'''

#import all the librarys
import pandas as pd
import numpy as np
import matplotlib as plt
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report
import pickle
import warnings
warnings.filterwarnings('ignore')

#take the breast_cancer dataset
df=pd.read_csv("custom_diabetes_dataset.csv") # paste the file name here

#to remove unwanded columns in the dataset
df=df.drop(['Source_Year'],axis=1)

# in the gender column is a text so convert into a number o means mail 1 means female  0 using the map method

df['Gender']=df['Gender'].map({'Female':0,'Male':1}).astype(int)

#if any duplicates in the datset removes that duplicates in that dataset
df=df.dropna()
print(df)



#independent columns in a varilble capital X and dependent columns in y

X=df.iloc[ : , : -1]
y=df.iloc[ : , -1]

#now we split the data into a training and testing part

x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)


#give data to alg(LogisticRegression)

reg=DecisionTreeClassifier(criterion="entropy")

reg.fit(x_train,y_train)

#training performance

#to predict the values

train_prediction_values=reg.predict(x_train)

# to find the confusion_metrix training data
print(confusion_matrix(y_train,train_prediction_values))

#to find the accuracy_score training data
print(f"accuracy score of the training data was:{accuracy_score(y_train,train_prediction_values)}")

#to find the classification_report in training data

print(classification_report(y_train,train_prediction_values))

print('=========================================')
#testing performance

#to predict the values in test

test_prediction_values=reg.predict(x_test)

#to find the confusion_metrix in the testing data

print(confusion_matrix(y_test,test_prediction_values))

#to find the accuracy score of testing data was

print(f"the testing accuracy was:{accuracy_score(y_test,test_prediction_values)}")

#to find the classification report for the testing data was

print(f"{classification_report(y_test,test_prediction_values)}")

#predict own data point

Age=18
Gender=0
Bmi=13.98
Systolic_Bp=150.09
Diastolic_Bp=67.89
Hba1c_level=3.4

result=reg.predict([[Age,Gender,Bmi,Systolic_Bp,Diastolic_Bp,Hba1c_level]])[0]


if result==0:
  print(f"The Diabetes_status was  : No diabetes")

elif result==1:
    print(f"the Diabetes_status was : Prediabetes")

else:
  print(f"The Diabetes_Status was  : Diabetes")


#save the model
import pickle
with open("Decision_Tree_Diabates.pkl","wb") as f:
    pickle.dump(reg,f)
#load the model

with open("Decision_Tree_Diabates.pkl","rb") as p:
    m=pickle.load(p)

#check the model is predicted or not
Age=18
Gender=0
Bmi=13.98
Systolic_Bp=150.09
Diastolic_Bp=67.89
Hba1c_level=3.4

model_check=m.predict([[Age,Gender,Bmi,Systolic_Bp,Diastolic_Bp,Hba1c_level]])[0]



if model_check==0:
  print(f"The Diabetes_status was  : No diabetes")

elif model_check==1:
    print(f"the Diabetes_status was : Prediabetes")

else:
  print(f"The Diabetes_Status was  : Diabetes")

