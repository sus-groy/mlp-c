#include "dataset.hpp"
#include "neural_net.hpp"
#include "optimizers.hpp"

#include <iostream>

using namespace std;

int main(){
    std::srand(static_cast<unsigned int>(std::time(nullptr)));
    cout << "1. Create dataset for boolean logic gate OR.\n";
    cout << "2. Create dataset for boolean logic gate AND.\n";
    cout << "3. Create dataset for boolean logic gate XOR.\n";
    cout << "4. Create dataset for boolean logic gate XNOR.\n";
    int ch;
    std:: cin >> ch;
    Dataset ds;
    int var_count;
    switch(ch){
        case 1: 
            cout << "Enter number of variables:\n";
            cin >> var_count;
            ds = Dataset(OR, var_count);
            cout << "Created dataset successfully.\n";
        break;
        case 2:
            cout << "Enter number of variables:\n";
            cin >> var_count;
            ds = Dataset(AND, var_count);
            cout << "Created dataset successfully.\n";
        break;
        case 3:
            cout << "Enter number of variables:\n";
            cin >> var_count;
            ds = Dataset(XOR, var_count);
            cout << "Created dataset successfully.\n";
        break;
        case 4:
            cout << "Enter number of variables:\n";
            cin >> var_count;
            ds = Dataset(XNOR, var_count);
            cout << "Created dataset successfully.\n";
        break;
        default: cerr << "Invalid option.\n";
        exit(1);
    }

    NeuralNet nn;
    nn.add_layer(var_count, RELU);
    nn.add_layer(var_count * 2, RELU);
    nn.add_layer(1, SIGMOID);

    std::cout << "Enter learning rate: ";
    float learning_rate; cin >> learning_rate;
    std::cout << "Enter number of epochs: ";
    int epochs; cin >> epochs;
    std::cout << "Enter batch size: ";
    int batch_size; cin >> batch_size;

    PlainSGD psgd(learning_rate);
    nn.train(epochs, ds, MEAN_SQ_ERR, batch_size, psgd, 0.1);

    std::cout << "Output prediction test. \n\n";
    FloatMatrix2D test_inputs(var_count, 1);
    std::cout << "Enter values of test inputs one by one:\n";
    for(int i = 0; i < var_count; i++)
        cin >> test_inputs[i, 0];
    std::cout << "Predicted output : " << nn.get_prediction(test_inputs) << std::endl;

    return 0;
}