#include "optimizers.hpp"

Optimizer::Optimizer(float learning_rate){
    this->learning_rate = learning_rate;
}

PlainSGD::PlainSGD(float learning_rate):Optimizer(learning_rate){}

void PlainSGD::gradient_descent(NeuralNet &net){
    for(int l = 0; l < net.layers_count; l++){
        net.layers[l].weight_mtrx -= net.layers[l].grad_weights * learning_rate;
        net.layers[l].bias_mtrx -= net.layers[l].grad_biases * learning_rate;
    }
}


Momentum::Momentum(float learning_rate):Optimizer(learning_rate){}
void Momentum::gradient_descent(NeuralNet &net){}


Adam::Adam(float learning_rate):Optimizer(learning_rate){}
void Adam::gradient_descent(NeuralNet &net){}