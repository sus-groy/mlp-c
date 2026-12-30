#ifndef MATRIX_IMPLEMENTATION
#define MATRIX_IMPLEMENTATION

#include <ostream>

struct FloatMatrix2D{
    int rows;   //value not dynamic
    int cols;    // value not dynamic
    float *buf;     // buffer is linear, access using get_val/set_val(FlatMatrix2D, i, j)

    FloatMatrix2D();

    ~FloatMatrix2D();

    FloatMatrix2D(int rows, int cols);

    FloatMatrix2D(const FloatMatrix2D &mat);

    void operator=(const FloatMatrix2D &other);

// ^ copy constructor
    float& operator[](int i, int j);

    const float& operator[](int i, int j) const;
   
    void clear_values();

    void fill_random_values();

    FloatMatrix2D operator+(const FloatMatrix2D &other) const;

    void operator+=(const FloatMatrix2D &other);

    FloatMatrix2D operator-(const FloatMatrix2D &other) const;

    void operator-=(const FloatMatrix2D &other);

    /* Returns this * new float matrix `other` */
    FloatMatrix2D operator*(const FloatMatrix2D &other) const;

    FloatMatrix2D operator*(float scale);

    void operator*=(float scale);

    FloatMatrix2D post_multiply_transpose_of(const FloatMatrix2D &mat_to_be_transposed) const;

    FloatMatrix2D pre_mutiply_transpose_of(const FloatMatrix2D &mat_to_be_transposed) const;

    FloatMatrix2D hadmard_product(const FloatMatrix2D &other) const;

    void apply_scale(float scale);

    void apply_fn(float (*fn)(float));

    friend std::ostream& operator<<(std::ostream &x, const FloatMatrix2D &mat);
};

#endif