from django.shortcuts import render
from django.shortcuts import render,redirect
from django.contrib.auth.models import User
from django.contrib import messages
from django.contrib.auth import login ,logout,authenticate
from django.shortcuts import get_object_or_404

# Create your views here.
def home(request):
    return render(request,'home.html')
def register(request):
    if request.method == 'POST':
        First_Name = request.POST['name']
        Email = request.POST['email']
        username = request.POST['username']
        password = request.POST['password']
        confirmation_password = request.POST['cnfm_password']
        if password == confirmation_password:
            if User.objects.filter(username=username).exists():
                messages.error(request, 'Username already exists, please choose a different one.')
                return redirect('register')
            else:
                if User.objects.filter(email=Email).exists():
                    messages.error(request, 'Email already exists, please choose a different one.')
                    return redirect('register')
                else:
                    user = User.objects.create_user(
                        username=username,
                        password=password,
                        email=Email,
                        first_name=First_Name,
                    )
                    user.save()
                    return redirect('login')
        else:
            messages.error(request, 'Passwords do not match.')
        return render(request, 'register.html')
    return render(request, 'register.html')
def login_view(request):
    if request.method == "POST":
        username = request.POST.get('username')
        password = request.POST.get('password')
        if User.objects.filter(username=username).exists():
            user=User.objects.get(username=username)
            if user.check_password(password):
                user = authenticate(username=username,password=password)
                if user is not None:
                    login(request,user)
                    messages.success(request,'login successfull')
                    return redirect('/')
                else:
                   messages.error(request,'please check the Password Properly')
                   return redirect('login')
            else:
                messages.error(request,"please check the Password Properly")  
                return redirect('login') 
        else:
            messages.error(request,"username doesn't exist")
            return redirect('login')
    return render(request,'login.html')
# Load and preprocess the dataset
def logout_view(request):
    logout(request)
    return redirect('login')


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score, precision_score, recall_score
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import ExtraTreesClassifier
le = LabelEncoder()
scaler = StandardScaler()
global X_train, X_test, y_train, y_test
lodeddata=None
def load_data(request):
    global X_train, X_test, y_train, y_test
    global lodeddata
    data = pd.read_csv(r'static/ObesityDataSet_raw_and_data_sinthetic.csv')
    f = ['Gender','Age','Height', 'Weight', 'family_history_with_overweight','FAVC','FCVC','NCP','CAEC', 'SMOKE','SCC','CH2O', 'FAF', 'TUE','CALC','MTRANS','NObeyesdad']
    for i in f:
        data[i]  = le.fit_transform(data[i])
    from scipy.stats import zscore

    z_scores = np.abs(zscore(data))
    outliers = (z_scores > 3).all(axis=1)

    # Remove outliers (if applicable)
    data = data[~outliers]
    X = data.drop(['NObeyesdad'], axis = 1)
    X_scaled = scaler.fit_transform(X)
    y = data['NObeyesdad']
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    output = (
            "Data loaded successfully for training the model"
            + "<br><strong>Train Data:</strong><br>"
            + "<strong>X_train Shape:</strong> " + str(X_train.shape)
            + "<br><strong>Y_train Shape:</strong> " + str(y_train.shape)
        )
    lodeddata=True
    return render(request, 'prediction.html', {'output': output})
def PerformanceMetrics(model_name, y_true, y_pred):
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='weighted'),
        'Recall': recall_score(y_true, y_pred, average='weighted'),
        'F1-Score': f1_score(y_true, y_pred, average='weighted')
    }
    return metrics
model1=None

def load_model(request):
    global model1
    if lodeddata is None:
        data='please load the model First'
        return render(request, 'prediction.html', {'output': data})  
    else:
        model1 = ExtraTreesClassifier()
        model1.fit(X_train, y_train)
        y_pred = model1.predict(X_test)
        metrics1 = PerformanceMetrics('ExtraTreesClassifier', y_test, y_pred)

        # Train Voting Classifier
        clf1 = LogisticRegression()
        clf2 = RandomForestClassifier()
        clf3 = SVC()

        model2 = VotingClassifier(estimators=[('lr', clf1), ('rf', clf2), ('svc', clf3)], voting='hard')
        model2.fit(X_train, y_train)
        y_pred1 = model2.predict(X_test)
        metrics2 = PerformanceMetrics('VotingClassifier', y_test, y_pred1)

        # Create a DataFrame with results
        output = pd.DataFrame([metrics1, metrics2])

        return render(request, 'prediction.html', {'output': output.to_html(classes="table table-bordered")})

def prediction(request):
    if request.method == 'POST' and request.FILES.get('file'):
        uploaded_file = request.FILES['file']
        test=pd.read_csv(uploaded_file)
        test=test.drop(['Unnamed: 0'],axis=1)
        f = ['Gender','Age','Height', 'Weight', 'family_history_with_overweight','FAVC','FCVC','NCP','CAEC', 'SMOKE','SCC','CH2O', 'FAF', 'TUE','CALC','MTRANS']
        for i in f:
            test[i]  = le.fit_transform(test[i])
        from scipy.stats import zscore
        z_scores = np.abs(zscore(test))
        outliers = (z_scores > 3).all(axis=1)

        # Remove outliers (if applicable)
        test = test[~outliers]
        test1  = scaler.fit_transform(test)
        if model1 is None:
            data='please load the model First'
            return render(request, 'prediction.html', {'output': data})
        else:
            predict=model1.predict(test1)
            data = []  # This will hold the rows and results
            for i, p in enumerate(predict):
                row_data = test.iloc[i]  # Get the row data
                if p == 0:
                    data.append({
                        'row': row_data, 
                        'message': f"Row {i}: ************************************************** Normal_Weight"
                    })
                elif p==1:
                    data.append({
                        'row': row_data, 
                        'message': f"Row {i}: ************************************************** Overweight_Level_I"
                    })
                elif p==2:
                    data.append({
                        'row': row_data, 
                        'message': f"Row {i}: ************************************************** Overweight_Level_II"
                    })
                elif p==3:
                    data.append({
                        'row': row_data, 
                        'message': f"Row {i}: ************************************************** Insufficient_Weight"
                    })
                elif p==4:
                    data.append({
                        'row': row_data, 
                        'message': f"Row {i}: ************************************************** Obesity_Type_II"
                    })
                else:
                    data.append({
                        'row': row_data, 
                        'message': f"Row {i}: ************************************************** Obesity_Type_III"
                    })  
            return render(request,'prediction.html',{'data':data})
    return render(request,'prediction.html',{'test':True})