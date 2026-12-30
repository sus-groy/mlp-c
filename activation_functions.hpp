#ifndef ACTIVATION_FUNCTIONS_IMPLEMENTATION
#define ACTIVATION_FUNCTIONS_IMPLEMENTATION

float relu(float x);

float relu_slope_wrt_x(float post_actvn_val);

float sigmoid(float x);

float sigmoid_slope_wrt_x(float post_actvn_val);

typedef enum{
    RELU = 0,
    SIGMOID
}ActivationFunctType;

typedef float (*ActivationFunction)(float pre_activation_value); 

ActivationFunction get_actvn_fn(ActivationFunctType actv_fn_type);

typedef float (*ActivationDerivative)(float pre_actvn);    // da/dz

ActivationDerivative get_actvn_derv(ActivationFunctType actvn_fn_type);


#endif