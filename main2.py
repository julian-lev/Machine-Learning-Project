import argparse

import numpy as np
import matplotlib.pyplot as plt
from torchinfo import summary

from src.data import load_data
from src.methods.dummy_methods import DummyClassifier
from src.methods.kmeans import KMeans
from src.methods.logistic_regression import LogisticRegression
from src.methods.svm import SVM
from src.methods.pca import PCA
from src.methods.deep_network import MLP, CNN, Trainer
from src.utils import normalize_fn, append_bias_term, accuracy_fn, macrof1_fn, get_n_classes


def main(args):
    """
    The main function of the script. Do not hesitate to play with it
    and add your own code, visualization, prints, etc!

    Arguments:
        args (Namespace): arguments that were parsed from the command line (see at the end 
                          of this file). Their value can be accessed as "args.argument".
    """
    ## 1. First, we load our data and flatten the images into vectors
    xtrain, xtest, ytrain, ytest = load_data(args.data)
    
    xtrain = xtrain.reshape(xtrain.shape[0], -1)
    xtest = xtest.reshape(xtest.shape[0], -1)

    ## 2. Then we must prepare it. This is were you can create a validation set,
    #  normalize, add bias, etc.

    # Make a validation set
    if not args.test:
        # Splitting the training set in training and validation sets
        length = int(xtrain.shape[0]/2 + xtrain.shape[0]/4)
        xtest  = xtrain[length :]
        ytest  = ytrain[length :]
        xtrain = xtrain[: length]
        ytrain = ytrain[: length]
    
    # Normalising the data with Z-score standardisation
    mean   = np.mean(xtrain, 0)
    std    = np.std(xtrain, 0)
    xtrain = normalize_fn(xtrain, mean, std)
    xtest  = normalize_fn(xtest, mean, std)

    input_size = xtrain.shape[1]
    
    

    # Dimensionality reduction (MS2)
    if args.use_pca or not args.test: # we always need pca data for grid search if args.test = False
        if args.use_pca:
            print("Using PCA")
        pca_obj = PCA(d=args.pca_d)
        pca_obj.find_principal_components(xtrain)
        xtrain_pca = pca_obj.reduce_dimension(xtrain)
        xtest_pca = pca_obj.reduce_dimension(xtest)


    ## 3. Initialize the method you want to use.

    # Neural Networks (MS2)
    if args.method == "nn":
        print("Using deep network")

        # Prepare the model (and data) for Pytorch
        # Note: you might need to reshape the image data depending on the network you use!

        n_classes = get_n_classes(ytrain)
        if args.nn_type == "mlp":
            model = MLP(input_size, n_classes, args.mlp_n_layers, args.mlp_dimension_layer)

        elif args.nn_type == "cnn":
            xtrain = xtrain.reshape(xtrain.shape[0],1,32,32)
            xtest = xtest.reshape(xtest.shape[0],1,32,32)
            model = CNN(1, n_classes, filters=tuple(args.nn_cnn_filters))
        
        summary(model)

        # Trainer object
        method_obj = Trainer(model, lr=args.lr, epochs=args.max_iters, batch_size=args.nn_batch_size)
    
    # Follow the "DummyClassifier" example for your methods (MS1)
    elif args.method == "dummy_classifier":
        method_obj =  DummyClassifier(arg1=1, arg2=2)
    elif args.method == "kmeans":
        method_obj = KMeans(K=args.K, max_iters=args.max_iters)
    elif args.method == "logistic_regression":
        method_obj = LogisticRegression(lr=args.lr, max_iters=args.max_iters)
    elif args.method == "svm":
        method_obj = SVM(C=args.svm_c, kernel=args.svm_kernel, gamma=args.svm_gamma, degree=args.svm_degree, coef0=args.svm_coef0)
    else:
        raise ValueError("No valid method argument passed.")
    

    ## 4. Train and evaluate the method

    # Fit (:=train) the method on the training data
    preds_train = method_obj.fit(xtrain if not args.use_pca else xtrain_pca, ytrain)
        
    # Predict on unseen data
    preds = method_obj.predict(xtest if not args.use_pca else xtest_pca)


    ## Report results: performance on train and valid/test sets
    acc = accuracy_fn(preds_train, ytrain)
    macrof1 = macrof1_fn(preds_train, ytrain)
    print(f"\nTrain set: accuracy = {acc:.3f}% - F1-score = {macrof1:.6f}")

    acc = accuracy_fn(preds, ytest)
    macrof1 = macrof1_fn(preds, ytest)
    print(f"Test set:  accuracy = {acc:.3f}% - F1-score = {macrof1:.6f}")

    ### WRITE YOUR CODE HERE if you want to add other outputs, visualization, etc.

    if not args.test:
        param = dict(
            K_options=list(np.arange(10, 101, 5, dtype=int)),
            lr_options=[0.0075, 0.00625, 0.005, 0.001, 0.0005, 0.0001, 0.00005, 0.00001,0.000005],
            svm_c_options=[15, 10, 5, 1, 0.1],
            svm_kernel_options=["poly"],
            svm_gamma_options=[0.005,0.0075, 0.01,0.05, 0.1, 1],
            svm_degree_options=[2],
            svm_coef0_options=[1],
            pca_options=[False, True],
            mlp_lr_options=[1e-1],
            mlp_iteration_options=[200],
            mlp_n_layers_options=[2, 3, 4, 5],
            mlp_dimension_options=[50, 100, 300, 500],
            cnn_filter_options=[(32, 64, 0, 0, 64, 0), (64, 32, 0, 0, 64, 0), #2 conv ,1fc
                                (32, 64, 0, 0, 128, 64),(32, 64, 0, 0, 128, 64), #2 conv, 2fc

                                (32, 32, 32,0, 50, 0), (16, 64, 32,0, 50, 0), (16, 32, 64,0, 50, 0), (32, 32, 32,0, 100, 0), (16, 64, 32,0, 100, 0), (16, 32, 64,0, 100, 0),#3 conv, 1fc
                                (16, 64, 32,0, 50, 50), (16, 32, 64,0, 50, 50), #3 conv 2fc
                                
                                (18,25,36,50, 64,0), (18,25,36,50, 128,0), (16,32,16,32,128,0), (64,32,16,32,128,0), #4conf, 1fc
                                (18,25,36,50, 120,60)
                                ],
            cnn_lr_options=[1e-1],
            cnn_iteration_options=[50]
        )
        output = []

        for pca in param["pca_options"]:
            xtrain_grid = xtrain_pca if pca else xtrain
            xtest_grid = xtest_pca if pca else xtest
            if args.method == "kmeans":
                for K in param["K_options"]:
                    method_obj = KMeans(K=K, max_iters=args.max_iters)
                    accuracy = eval_params(method_obj, xtrain_grid, ytrain, xtest_grid, ytest)
                    output.append((accuracy, [pca, K]))

            elif args.method == "logistic_regression":
                for lr in param["lr_options"]:
                    method_obj = LogisticRegression(lr=lr, max_iters=args.max_iters)
                    accuracy = eval_params(method_obj, xtrain_grid, ytrain, xtest_grid, ytest)
                    output.append((accuracy, [pca, lr]))

            elif args.method == "svm":
                for C in param["svm_c_options"]:
                    for kernel in param["svm_kernel_options"]:
                        if kernel == "linear":
                            method_obj = SVM(C=C, kernel=kernel)
                            accuracy = eval_params(method_obj, xtrain_grid, ytrain, xtest_grid, ytest)
                            output.append((accuracy, [pca, C, kernel]))

                        if kernel == "rbf":
                            for gamma in param["svm_gamma_options"]:
                                method_obj = SVM(C=C, kernel=kernel, gamma=gamma)
                                accuracy = eval_params(method_obj, xtrain_grid, ytrain, xtest_grid, ytest)
                                output.append((accuracy, [pca, C, kernel, gamma]))

                        if kernel == "poly":
                            for gamma in param["svm_gamma_options"]:
                                for degree in param["svm_degree_options"]:
                                    for coef0 in param["svm_coef0_options"]:
                                        method_obj = SVM(C=C, kernel=kernel, gamma=gamma, degree=degree, coef0=coef0)
                                        accuracy = eval_params(method_obj, xtrain_grid, ytrain, xtest_grid, ytest)
                                        output.append((accuracy, [pca, C, kernel, gamma, degree, coef0]))

        if args.method == "nn":
            n_classes = get_n_classes(ytrain)
            if args.nn_type == "mlp":
                for n_layers in param["mlp_n_layers_options"]:
                    for dimension in param["mlp_dimension_options"]:
                        for lr in param["mlp_lr_options"]:
                            for itera in param["mlp_iteration_options"]:
                                
                                model = MLP(input_size, n_classes, n_layers, dimension)
                                summary(model)
                                method_obj = Trainer(model, lr=lr, epochs=itera, batch_size=args.nn_batch_size)
                                accuracy = eval_params(method_obj, xtrain, ytrain, xtest, ytest)
                                output.append((accuracy, [n_layers,dimension,lr, itera]))

            if args.nn_type == "cnn":
                xtrain = xtrain.reshape(xtrain.shape[0],1,32,32)
                xtest = xtest.reshape(xtest.shape[0],1,32,32)
                for filt in param["cnn_filter_options"]:
                    for lr in param["cnn_lr_options"]:
                        for itera in param["cnn_iteration_options"]:
                            model = CNN(1, n_classes, filters=filt)
                            summary(model)
                            method_obj = Trainer(model, lr=lr, epochs=itera, batch_size=args.nn_batch_size)
                            accuracy = eval_params(method_obj, xtrain, ytrain, xtest, ytest)
                            output.append((accuracy, [filt, lr, itera]))

        print(output)
        best = output[np.argmax(np.array([obj[0] for obj in output]))]
        print(best)
        if args.method == "kmeans":
            ### prepare plotdata   (accuracy, [pca, K])
            output_plotdata_pca = [obj for obj in output if obj[1][0]] #pca = true
            plot_acc_pca = [obj[0] for obj in output_plotdata_pca] #accuracies
            plot_K_pca = [obj[1][1] for obj in output_plotdata_pca]

            output_plotdata_NOpca = [obj for obj in output if not obj[1][0]] #pca = false
            plot_acc_NOpca = [obj[0] for obj in output_plotdata_NOpca] #accuracies
            plot_K_NOpca = [obj[1][1] for obj in output_plotdata_NOpca]
            ##create plot
            plt.plot(plot_K_pca,plot_acc_pca, label= "With PCA")
            plt.plot(plot_K_NOpca,plot_acc_NOpca, label= "No PCA")
            plt.title("accuracy for K-means, with PCA")
            plt.xlabel("K-Value")
            plt.ylabel("accuracy [%]")
            plt.legend()
            plt.show()

        if args.method == "logistic_regression":
            ### prepare plotdata   (accuracy, [pca, lr])
            output_plotdata_pca = [obj for obj in output if obj[1][0]] #pca = true
            plot_acc_pca = [obj[0] for obj in output_plotdata_pca] #accuracies
            plot_K_pca = [obj[1][1] for obj in output_plotdata_pca]

            output_plotdata_NOpca = [obj for obj in output if  not obj[1][0]] #pca = false
            plot_acc_NOpca = [obj[0] for obj in output_plotdata_NOpca] #accuracies
            plot_K_NOpca = [obj[1][1] for obj in output_plotdata_NOpca]
            ##create plot
            plt.semilogx(plot_K_pca,plot_acc_pca, label= "With PCA")
            plt.semilogx(plot_K_NOpca,plot_acc_NOpca, label= "No PCA")
            plt.title("accuracy for logistic regression, with PCA")
            plt.xlabel("learnig rate lr")
            plt.ylabel("accuracy [%]")
            plt.legend()
            plt.show()
        
        if args.method == "svm":
            ## svm output obj struct = (accuracy, [pca, C, kernel, gamma, degree, coef0])
            ##idx:  of var "?"      obj[1][?]        0   1   2       3       4       5


            ### prepare plotdata #gamma idx= 3
            output_plotdata_pca = [obj for obj in output if np.all( np.array(obj[1])[[1,2,4,5]] == np.array(best[1])[[1,2,4,5]] ) and obj[1][0]] #take pca, best arguments and all gammas
            plot_acc_pca = [obj[0] for obj in output_plotdata_pca] #accuracies
            plot_gamma_pca = [obj[1][3] for obj in output_plotdata_pca]

            output_plotdata_NOpca = [obj for obj in output if np.all( np.array(obj[1])[[1,2,4,5]] == np.array(best[1])[[1,2,4,5]] ) and not obj[1][0]] #pca=false, best arguments and all gammas
            plot_acc_NOpca = [obj[0] for obj in output_plotdata_NOpca] #accuracies
            plot_gamma_NOpca = [obj[1][3] for obj in output_plotdata_NOpca]

            ##create plot
            plt.plot(plot_gamma_pca,plot_acc_pca, label= "With PCA")
            plt.plot(plot_gamma_NOpca,plot_acc_NOpca, label= "No PCA")
            plt.title(f"accuracy for svm, w/ pca= {best[1][0]}, C= {best[1][1]} kernel= {best[1][2]}, degree= {best[1][4]},coef0= {best[1][5]}")
            plt.xlabel("gamma")
            plt.ylabel("accuracy [%]")
            plt.legend()
            plt.show()
        

        if args.method == "nn":
            if args.nn_type =="mlp": #(accuracy, [n_layers,dimension,lr, itera]) NLAYERS
                output_plotdata = [obj for obj in output if np.all( np.array(obj[1])[[1,2,3]]== np.array(best[1])[[1,2,3]] )]
                plot_acc = [obj[0] for obj in output_plotdata]
                plot_layers = [obj[1][0] for obj in output_plotdata]

                ##create plot
                plt.plot(plot_layers,plot_acc, label= "accuracy")
                plt.title(f"accuracy for mlp, w/ dimensions ={best[1][1]} lr= {best[1][2]}, itera= {best[1][3]}")
                plt.xlabel("n_layers")
                plt.ylabel("accuracy [%]")
                plt.legend()
                plt.show()                
                
                #(accuracy, [n_layers,dimension,lr, itera]) dimensions
                output_plotdata = [obj for obj in output if np.all( np.array(obj[1])[[0,2,3]]== np.array(best[1])[[0,2,3]] )]
                plot_acc = [obj[0] for obj in output_plotdata]
                plot_dimensions = [obj[1][1] for obj in output_plotdata]

                ##create plot
                plt.plot(plot_dimensions,plot_acc, label= "accuracy")
                plt.title(f"accuracy for mlp, w/ n_layers ={best[1][0]}, lr= {best[1][2]}, itera= {best[1][3]}")
                plt.xlabel("dimensions")
                plt.ylabel("accuracy [%]")
                plt.legend()
                plt.show()                
                

            if args.nn_type == "cnn": #(accuracy, [filt, lr, itera])
                output_plotdata = [obj for obj in output if np.all( np.array(obj[1])[[1,2]]== np.array(best[1])[[1,2]])]
                plot_acc = [obj[0] for obj in output_plotdata]
                plot_architecture_idx = range(len(plot_acc))

                ##create plot
                plt.scatter(plot_architecture_idx,plot_acc,marker='.', label= "accuracy")

                labels = [str(obj[1][0]) for obj in output_plotdata]

                # Add labels to each point
                for i, label in enumerate(labels):
                    plt.text(plot_architecture_idx[i], plot_acc[i], label, ha='center', va='bottom',fontsize =6)

                plt.title(f"accuracy for CNN architecture")
                plt.xlabel("Architecures")
                plt.ylabel("accuracy [%]")
                plt.legend()
                plt.show()
                

        


def eval_params(method_obj, xtrain, ytrain, xtest, ytest):
    method_obj.fit(xtrain, ytrain)
    preds = method_obj.predict(xtest)
    return accuracy_fn(preds, ytest)

if __name__ == '__main__':
    # Definition of the arguments that can be given through the command line (terminal).
    # If an argument is not given, it will take its default value as defined below.
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default="dataset_HASYv2", type=str, help="the path to wherever you put the data, if it's in the parent folder, you can use ../dataset_HASYv2")
    parser.add_argument('--method', default="dummy_classifier", type=str, help="dummy_classifier / kmeans / logistic_regression / svm / nn (MS2)")
    parser.add_argument('--K', type=int, default=10, help="number of clusters for K-Means")
    parser.add_argument('--lr', type=float, default=1e-5, help="learning rate for methods with learning rate")
    parser.add_argument('--max_iters', type=int, default=100, help="max iters for methods which are iterative")
    parser.add_argument('--test', action="store_true", help="train on whole training data and evaluate on the test data, otherwise use a validation set")
    parser.add_argument('--svm_c', type=float, default=1., help="Constant C in SVM method")
    parser.add_argument('--svm_kernel', default="linear", help="kernel in SVM method, can be 'linear' or 'rbf' or 'poly'(polynomial)")
    parser.add_argument('--svm_gamma', type=float, default=1., help="gamma prameter in rbf/polynomial SVM method")
    parser.add_argument('--svm_degree', type=int, default=1, help="degree in polynomial SVM method")
    parser.add_argument('--svm_coef0', type=float, default=0., help="coef0 in polynomial SVM method")

    ### WRITE YOUR CODE HERE: feel free to add more arguments here if you need!

    # MS2 arguments
    parser.add_argument('--use_pca', action="store_true", help="to enable PCA")
    parser.add_argument('--pca_d', type=int, default=200, help="output dimensionality after PCA")
    parser.add_argument('--nn_type', default="mlp", help="which network to use, can be 'mlp' or 'cnn'")
    parser.add_argument('--nn_batch_size', type=int, default=64, help="batch size for NN training")

    # custom arguments
    parser.add_argument('--nn_cnn_filters', nargs='+', type=int, default=(16, 32, 64, 0, 120, 0), help="filters for cnn" )
    parser.add_argument('--mlp_n_layers', type=int, default=None, help="number of hidden layers in the mlp")
    parser.add_argument('--mlp_dimension_layer', type=int, default=None, help="Dimensionality of the hidden layers (if defined then all hidden layers have dimensionality = mlp_dimension_layer)")


    

    # "args" will keep in memory the arguments and their values,
    # which can be accessed as "args.data", for example.
    args = parser.parse_args()
    main(args)
