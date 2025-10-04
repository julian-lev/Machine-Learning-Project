import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

## MS2
    
class MLP(nn.Module):
    """
    An MLP network which does classification.

    It should not use any convolutional layers.
    """

    def __init__(self, input_size, n_classes, n_layers = None , dimension_layer = None):
        """
        Initialize the network.
        
        You can add arguments if you want, but WITH a default value, e.g.:
            __init__(self, input_size, n_classes, my_arg=32)
        
        Arguments:
            input_size (int): size of the input
            n_classes (int): number of classes to predict
            n_layers (int): if this is defined, the architecture will have n_layers hidden layers
            dimension_layer (int): if this is defined, the hidden layers will all be of dimension dimension_layer

        """
        super().__init__()
        self.n_layers = n_layers
        self.dimension_layer = dimension_layer
        if (n_layers == None or dimension_layer == None):
            # default architecture
            print(input_size)
            self.fc1 = nn.Linear(input_size, 512)
            self.fc2 = nn.Linear(512, 256)
            self.fc3 = nn.Linear(256, 128)
            self.fc4 = nn.Linear(128, n_classes)
        else:
            # defined architecture
            self.fc_list = []
            self.fc1  = nn.Linear(1024, dimension_layer)
            for i in range(n_layers - 2):
                fc = nn.Linear(dimension_layer,dimension_layer)
                self.fc_list.append(fc)

            self.fc_last  = nn.Linear(dimension_layer, n_classes)

            


        
        
    def forward(self, x):
        """
        Predict the class of a batch of samples with the model.

        Arguments:
            x (tensor): input batch of shape (N, D)
        Returns:
            preds (tensor): logits of predictions of shape (N, C)
                Reminder: logits are value pre-softmax.
        """
       

        if (self.n_layers == None or self.dimension_layer == None):
            # default architecture
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = F.relu(self.fc3(x))
            return self.fc4(x)
            
        else:
            # defined architecture
            x = F.relu(self.fc1(x))
            for i in range(self.n_layers - 2):
                x = F.relu(self.fc_list[i](x))
            return self.fc_last(x)
        
        
        


class CNN(nn.Module):
    """
    A CNN which does classification.

    It should use at least one convolutional layer.
    """

    def __init__(self, input_channels, n_classes,filters=(16, 32, 64, 0, 120, 0)):
        """
        Initialize the network.
        
        You can add arguments if you want, but WITH a default value, e.g.:
            __init__(self, input_channels, n_classes, my_arg=32)
        
        Arguments:
            input_channels (int): number of channels in the input
            n_classes (int): number of classes to predict
            filters (arrayLike): [#ConvFilters1, #ConvFilters2, #ConvFilters3,#ConvFilters4, #fc_features1, #fc_features2]
                    #convFilters: dimension of the convolution, 
                    #fc_features: size of hidden layer for linear
                    default architechture: 3 convolutions with 16,32,64 layers
                                           1 hidden layer with 120 features

        """
        super(CNN, self).__init__()

        kernel_size = 3
        stride = 1
        padding = 1
        #NrConvFilters1, NrConvFilters2, NrConvFilters3 ,fc_features_1,fc_features_2 = filters
        
        self.NrConvFilters1 = filters[0]
        self.NrConvFilters2 = filters[1]
        self.NrConvFilters3 = filters[2]
        self.NrConvFilters4 = filters[3]

        self.fc_features_1 = filters[4]
        self.fc_features_2 = filters[5]

        # assign shape after convolution to self before executing the fc path for "MLP" 
        #target size  = 1024                         target size to match= 2048
        # ch 1 to match = 4 (1x max pull) 4^1               8 
        # ch 2 to match = 16 (2x max pull) 4^2              16
        # ch 3 to match = 64 (3x max pull) 4^3              64
        # ch 4 to match = 256 (4x max pull) 4^4             256

        # Formula: end_feature_nr/4 *1024 (1pull) -> = end_feature_nr *256 (256 = end size of 1 picture)
        #          end_feature_nr/16 *1024 (2pull)-> = end_feature_nr *64  (64 = end size of 1 picture)
        #          end_feature_nr/64 *1024 (3pull)-> = end_feature_nr *16  (16 = end size of 1 picture)
        #          end_feature_nr/256 *1024(4pull)-> = end_feature_nr *4  (4 = end size of 1 picture)

        if self.NrConvFilters4:
            self.post_conv_shp = self.NrConvFilters4 * 4
        elif self.NrConvFilters3:
            self.post_conv_shp = self.NrConvFilters3 * 16
        elif self.NrConvFilters2:
            self.post_conv_shp = self.NrConvFilters2 * 64
        else:
            self.post_conv_shp = self.NrConvFilters1 * 256


        ### WRITE YOUR CODE HERE
        self.conv2d1 = nn.Conv2d(input_channels, self.NrConvFilters1, kernel_size, stride=1, padding=1)
        self.conv2d2 = nn.Conv2d(self.NrConvFilters1, self.NrConvFilters2, kernel_size, stride=stride, padding=padding)
        self.conv2d3 = nn.Conv2d(self.NrConvFilters2, self.NrConvFilters3, kernel_size, stride=stride, padding=padding)
        self.conv2d4 = nn.Conv2d(self.NrConvFilters3, self.NrConvFilters4, kernel_size, stride=stride, padding=padding)
        
        if self.fc_features_2: 
            self.fc1 = nn.Linear(self.post_conv_shp, self.fc_features_1) 
            self.fc2 = nn.Linear(self.fc_features_1,self.fc_features_2)
            self.fc3 = nn.Linear(self.fc_features_2,n_classes)
        elif self.fc_features_1:
            self.fc1 = nn.Linear(self.post_conv_shp, self.fc_features_1)
            self.fc2 = nn.Linear(self.fc_features_1,n_classes)
        else:
            self.fc1 = nn.Linear(self.post_conv_shp, n_classes)

    def forward(self, x):
        """
        Predict the class of a batch of samples with the model.

        Arguments:
            x (tensor): input batch of shape (N, Ch, H, W)
        Returns:
            preds (tensor): logits of predictions of shape (N, C)
                Reminder: logits are value pre-softmax.
        """
        #### WRITE YOUR CODE HERE! 
        x = F.max_pool2d(F.relu(self.conv2d1(x)), 2)
        if self.NrConvFilters2:
            x = F.max_pool2d(F.relu(self.conv2d2(x)), 2)
        if self.NrConvFilters3:
            x = F.max_pool2d(F.relu(self.conv2d3(x)), 2)
        if self.NrConvFilters4:
            x = F.max_pool2d(F.relu(self.conv2d4(x)), 2)
        x = x.reshape((x.shape[0], -1))

        x = self.fc1(x) # if only 1 mlp layer were done after this step
        if self.fc_features_1: # if 2 layer Linear -> relu + f2
            x = F.relu(x)
            x = self.fc2(x)
        if self.fc_features_2: #if 3 layer linear -> relu + f3
            x = F.relu(x)
            x = self.fc3(x)
        
        return x


class Trainer(object):
    """
    Trainer class for the deep networks.

    It will also serve as an interface between numpy and pytorch.
    """

    def __init__(self, model, lr, epochs, batch_size):
        """
        Initialize the trainer object for a given model.

        Arguments:
            model (nn.Module): the model to train
            lr (float): learning rate for the optimizer
            epochs (int): number of epochs of training
            batch_size (int): number of data points in each batch
        """
        self.lr = lr
        self.epochs = epochs
        self.model = model
        self.batch_size = batch_size

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)

    def train_all(self, dataloader):
        """
        Fully train the model over the epochs. 
        
        In each epoch, it calls the functions "train_one_epoch". If you want to
        add something else at each epoch, you can do it here.

        Arguments:
            dataloader (DataLoader): dataloader for training data
        """
        for ep in range(self.epochs):
            self.train_one_epoch(dataloader)
            print(f"train step # {ep}")

            ### WRITE YOUR CODE HERE if you want to do add else at each epoch

    def train_one_epoch(self, dataloader):
        """
        Train the model for ONE epoch.

        Should loop over the batches in the dataloader. (Recall the exercise session!)
        Don't forget to set your model to training mode, i.e., self.model.train()!

        Arguments:
            dataloader (DataLoader): dataloader for training data
        """
        # Training.
        self.model.train()
        for it, batch in enumerate(dataloader):
            # 5.1 Load a batch, break it down in images and targets.
            x, y = batch

            # 5.2 Run forward pass.
            logits = self.model(x)
            
            
            # 5.3 Compute loss (using 'criterion').
            loss = self.criterion(logits, y)
            
            # 5.4 Run backward pass.
            loss.backward()
            # `torch.autograd.backward(loss)` also works
            
            # 5.5 Update the weights using 'optimizer'.
            self.optimizer.step()
            
            # 5.6 Zero-out the accumulated gradients.
            self.optimizer.zero_grad()
            # `model.zero_grad()` also works

            # print('\rEp {}/{}, it {}/{}: loss train: {:.2f}, accuracy train: {:.2f}'.
            #       format(ep + 1, self.epochs, it + 1, len(dataloader_train), loss,
            #              accuracy(logits, y)), end='')

    def predict_torch(self, dataloader):
        """
        Predict the validation/test dataloader labels using the model.

        Hints:
            1. Don't forget to set your model to eval mode, i.e., self.model.eval()!
            2. You can use torch.no_grad() to turn off gradient computation, 
            which can save memory and speed up computation. Simply write:
                with torch.no_grad():
                    # Write your code here.

        Arguments:
            dataloader (DataLoader): dataloader for validation/test data
        Returns:
            pred_labels (torch.tensor): predicted labels of shape (N,),
                with N the number of data points in the validation/test data.
        """
        # Validation.
        self.model.eval()
        pred_labels = []
        with torch.no_grad():
            for it, batch in enumerate(dataloader):
                # Get batch of data.
                x = batch[0]
                output = self.model(x)
                probabilities = F.softmax(output, dim=1)
                label = torch.argmax(probabilities, dim=1)
                pred_labels.append(label)

        return torch.cat(pred_labels)
    
    def fit(self, training_data, training_labels):
        """
        Trains the model, returns predicted labels for training data.

        This serves as an interface between numpy and pytorch.

        Arguments:
            training_data (array): training data of shape (N,D)
            training_labels (array): regression target of shape (N,)
        Returns:
            pred_labels (array): target of shape (N,)
        """
        # First, prepare data for pytorch
        train_dataset = TensorDataset(torch.from_numpy(training_data).float(), 
                                      torch.from_numpy(training_labels))
        train_dataloader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        self.train_all(train_dataloader)

        return self.predict(training_data)

    def predict(self, test_data):
        """
        Runs prediction on the test data.

        This serves as an interface between numpy and pytorch.
        
        Arguments:
            test_data (array): test data of shape (N,D)
        Returns:
            pred_labels (array): labels of shape (N,)
        """
        # First, prepare data for pytorch
        test_dataset = TensorDataset(torch.from_numpy(test_data).float())
        test_dataloader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False)

        pred_labels = self.predict_torch(test_dataloader)

        # We return the labels after transforming them into numpy array.
        return pred_labels.numpy()