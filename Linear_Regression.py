import numpy as np


class LinearRegression:

    def __init__(self,X,y):
       self.no_of_training_exp,self.no_of_features=X.shape
       self.theta=np.random.randn(1+self.no_of_features,1)
       self.y=y.reshape(-1,1)
       self.standardize(X)
       self.X=np.hstack((np.ones((X.shape[0],1)),self.X))


    def normal_equation(self):                # (X.T.X)^-1.X.T.y
        XT_X=np.dot(self.X.T,self.X)
        XT_Y=np.dot(self.X.T,self.y)
        self.theta=np.dot(np.linalg.inv(XT_X),XT_Y)


    def standardize(self,X):
        self.mean=np.mean(X,axis=0)
        self.std=np.std(X,axis=0)
        self.std[self.std==0]=1

        self.X=(X-self.mean)/self.std



    def fit(self,method="normal",eta=None,epochs=None,batch_size=None):
        if method=="normal":
          self.normal_equation()
        elif method=="batch_gd":
            self.batch_gradient_descent(eta,epochs)
        elif method=="sgd":
            self.stochastic_gradient_descent(eta,epochs)
        elif method=="sgd_annealing":
            self.SGD_with_annealing(epochs)
        elif method=="mini_batch":
            self.mini_batch_gradient_descent(eta,epochs,batch_size)
        else:
            raise ValueError(f"unknown fit method {method}")
    

    def predict(self,X_new):
        X_new_std=(X_new-self.mean)/self.std
        X_new_std=np.hstack((np.ones((X_new.shape[0],1)),X_new_std))
        return np.dot(X_new_std,self.theta)
    

    def evaluate(self,X_test,y_test):

        X_test_std=(X_test-self.mean)/self.std
        X_test_final=np.hstack((np.ones(X_test.shape[0],1),X_test_std))

        y_pred=np.matmul(X_test_final,self.theta)
        y_true=y_test.reshape(-1,1)

        mse=np.mean((y_pred-y_true)**2)
        rmse=np.sqrt(mse)
        mae=np.mean(np.abs(y_pred-y_true))

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot)

        return {
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2 Score": r2
        }


    

    def batch_gradient_descent(self,eta,epochs):

        for _ in range(epochs):
            
            cost=(np.matmul(self.X,self.theta)-self.y)/self.no_of_training_exp

            gradient=np.matmul(self.X.T,cost)

            self.theta-=eta*gradient

    

    def stochastic_gradient_descent(self,eta,epochs):
        
        for _ in range(epochs):

            index=np.random.choice(self.no_of_training_exp)

            exp=self.X[index:index+1,:]
            target=self.y[index:index+1]
            cost=np.matmul(exp,self.theta)-target

            self.theta-=eta*(np.dot(exp.T,cost))


    def SGD_with_annealing(self,epochs):

        t0,t1=5,50

        def learning_schedule(t):
            return t0/(t+t1)

        t=0

        for _ in range(epochs):

            for i in range(self.no_of_training_exp):
                index=np.random.randint(self.no_of_training_exp)

                xi=self.X[index:index+1,:]
                yi=self.y[index:index+1]    
                cost=np.matmul(xi,self.theta)-yi
                
                gradient=np.dot(xi.T,cost)

                eta=learning_schedule(t)

                self.theta-=eta*gradient

                t+=1

    
    def mini_batch_gradient_descent(self,eta,epochs,batch_size):
        
        m=self.X.shape[0]
        
        for _ in range(epochs):

            permutation=np.random.permutation(m)

            X_=self.X[permutation]
            y_=self.y[permutation]
            
            for i in range(0,m,batch_size):

                batch_x=X_[i:i+batch_size,:]
                batch_y=y_[i:i+batch_size,:]

                cost=(np.dot(batch_x,self.theta)-batch_y)/batch_x.shape[0]

                gradient=np.dot(batch_x.T,cost)

                self.theta-=eta*gradient






    





    

