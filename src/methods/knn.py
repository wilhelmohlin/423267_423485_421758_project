import numpy as np


class KNN(object):
    """
    kNN classifier object.
    """

    def __init__(self, k=2, task_kind="classification"):
        """
        Initialize the object and set its arguments.
        """
        self.k = k # number of nearest neighbors to use for prediction
        self.task_kind = task_kind # kind of task: "classification" or "regression"

    def fit(self, training_data, training_labels):
        """
        Trains the model, returns predicted labels for training data.

        Hint: Since KNN does not really have parameters to train, you can try saving
        the training_data and training_labels as part of the class. This way, when you
        call the "predict" function with the test_data, you will have already stored
        the training_data and training_labels in the object.

        Arguments:
            training_data (np.array): training data of shape (N,D)
            training_labels (np.array): labels of shape (N,)
        Returns:
            pred_labels (np.array): labels of shape (N,)
        """

        # store the training data and labels in the object for later use in prediction
        self.training_data = training_data
        self.training_labels = training_labels

        # predict the labels for the training data using the KNN algorithm, as presented in class
        pred_labels = self.predict(training_data)

        return pred_labels

    def predict(self, test_data):
        """
        Runs prediction on the test data.

        Arguments:
            test_data (np.array): test data of shape (N,D)
        Returns:
            test_labels (np.array): labels of shape (N,)
        """
        
        # initialize an array to store the predicted labels for the test data
        test_labels = np.zeros(test_data.shape[0], dtype=int)

        if self.task_kind == "classification":
            for i in range(test_data.shape[0]):
                dists = np.linalg.norm(self.training_data - test_data[i], axis=1) # compute the euclidean distance to all training data points
                knn_indices = np.argsort(dists)[:self.k] # get indices sorted by smallest distance and pick out the k smallest
                knn_labels = self.training_labels[knn_indices].astype(int) # get the corresponding labels of the k nearest neighbors (addiction level)
                test_labels[i] = np.bincount(knn_labels).argmax() # predict the label based on the majority vote among the k nearest neighbors
        elif self.task_kind == "regression":
            for i in range(test_data.shape[0]):
                dists = np.linalg.norm(self.training_data - test_data[i], axis=1) # compute the euclidean distance to all training data points
                knn_indices = np.argsort(dists)[:self.k] # get indices sorted by smallest distance and pick out the k smallest
                knn_labels = self.training_labels[knn_indices].astype(float) # get the corresponding labels of the k nearest neighbors (addiction score)
                test_labels[i] = np.mean(knn_labels) # predict the label based on the average of the k nearest neighbors (unweighted average)
        else:
            raise ValueError(f"Unknown task kind: {self.task_kind}")
            
        return test_labels
