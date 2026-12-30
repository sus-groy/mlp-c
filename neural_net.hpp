#ifndef NN_IMPLEMENTATION
#define NN_IMPLEMENTATION

#include "matrix.hpp"
#include "dataset.hpp"
#include "loss_functions.hpp"
#include "activation_functions.hpp"


struct NeuronLayer{
    int neuron_count;
    ActivationFunctType actvn_fn_type;

    FloatMatrix2D weight_mtrx; 
    FloatMatrix2D bias_mtrx;   // vector (cols = 1)  
    FloatMatrix2D neuron_outputs;  // Y = f(WX + B); evaluated when .activate() is called
    
    FloatMatrix2D grad_weights;
    FloatMatrix2D grad_biases;

    // input matrix not required as it is propagated from previous layer's outputs
    // i.e. this->input_mtrx = prev_layer.neuron_outputs
    
    void activate();
};

#define MAX_NUM_OF_LAYERS 50

class Optimizer;

struct NeuralNet{
    private:
        int max_neuron_cnt_in_a_lyr;    // required for calculating max size of delta/gamma vectors in back prop

    public:

    int layers_count;
    int total_parameters_count;
    NeuronLayer layers[MAX_NUM_OF_LAYERS];

    NeuralNet();
    
    void add_layer(int neuron_count, ActivationFunctType actv_fn_type);

    void feed_input(FloatMatrix2D &true_labels);

    void feed_input(Dataset &ds, int sample_number);

    void fwd_pass(FloatMatrix2D &true_labels);

    void fwd_pass(Dataset &ds, int sample_number);
    
    void display_outputs();

    void back_prop(LossFuncType loss_func_type, Dataset &ds, int sample_number);
    
    void optimiser_step(Optimizer &opt);

    void clear_gradients();

    void scale_gradients(float scale);

    void train(int epochs, Dataset &ds, LossFuncType loss_fn_type, int batch_size, Optimizer &opt, float acceptable_loss_threshold);

    FloatMatrix2D get_prediction(FloatMatrix2D &inputs);
};

#endif