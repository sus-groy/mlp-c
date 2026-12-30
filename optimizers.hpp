#ifndef OPTIMIZER_IMPLEMENTATION
#define OPTIMIZER_IMPLEMENTATION

#include "neural_net.hpp"

class Optimizer{

    public:
        float learning_rate;
        Optimizer(float learning_rate);
        virtual void gradient_descent(NeuralNet &net) = 0;
};

class PlainSGD: public Optimizer{
    public:
        PlainSGD(float learning_rate);
        void gradient_descent(NeuralNet &net) override;
};


class Momentum: public Optimizer{
    public:
        Momentum(float learning_rate);

        void gradient_descent(NeuralNet &net) override;
};


class Adam: public Optimizer{
    public:
        Adam(float learning_rate);
        void gradient_descent(NeuralNet &net) override;
};

inline void NeuralNet::optimiser_step(Optimizer &opt){
    opt.gradient_descent(*this);
}

#endif