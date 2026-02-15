from sklearn.linear_model import LogisticRegression

def train_logistic(X_train, y_train):
    model = LogisticRegression(
        solver="liblinear",
        max_iter=5000,
        C=0.1  
    )
    model.fit(X_train, y_train)
    return model
