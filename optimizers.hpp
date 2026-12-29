#include <iostream>
#include "neural_net.hpp"

class Optimizer{

    public:
        float learning_rate;
        Optimizer(float learning_rate){
            this->learning_rate = learning_rate;
        }
        virtual void gradient_descent(NeuralNet &net) = 0;
};

class PlainSGD: public Optimizer{
    public:
        PlainSGD(float learning_rate):Optimizer(learning_rate){

        }
        void gradient_descent(NeuralNet &net) override{
            for(int l = 0; l < net.layers_count; l++)
                net.layers[l].weight_mtrx -= learning_rate * net.layers[l].grad_weights;
        }
};


class Momentum: public Optimizer{
    public:
        Momentum(float learning_rate):Optimizer(learning_rate){

        }
        void gradient_descent(NeuralNet &net) override{

        }
};


class Adam: public Optimizer{
    public:
        Adam(float learning_rate):Optimizer(learning_rate){

        }
        void gradient_descent(NeuralNet &net) override{

        }
};
