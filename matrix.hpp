#ifndef MATRIX_IMPLEMENTATION
#define MATRIX_IMPLEMENTATION

#include <iostream>
#include <stdexcept>

float random_value(float limit) {
    float scale = (float)rand() / (float)RAND_MAX; // [0.0f, 1.0f]
    return (scale * 2.0f * limit) - limit;          // [-limit, limit]
}

void swap(float &a, float &b){
    float temp = a;
    a = b;
    b = temp;
}

struct FloatMatrix2D{
    int rows;   //value not dynamic
    int cols;    // value not dynamic
    float *buf;     // buffer is linear, access using get_val/set_val(FlatMatrix2D, i, j)

    FloatMatrix2D(){
        this->rows = 0;
        this->cols = 0;
        this->buf = nullptr;    // empty/uninitialised matrix
    }

    ~FloatMatrix2D(){
        delete[] this->buf;
    }

    FloatMatrix2D(int rows, int cols){
        this->rows = rows;
        this->cols = cols;
        buf = new float[rows * cols];
    }

    void operator=(const FloatMatrix2D &other){
        if(this == &other)
            return;
        if(!(this->rows == other.rows && this->cols == other.cols)){
            // only allocate new space in memory if dimensions are not same, otherwise overwrite elements directly
            delete[] this->buf;
            this->rows = other.rows;
            this->cols = other.cols;
            this->buf = new float[rows * cols];
        }
        for(int i = 0; i < rows * cols; i++)
            this->buf[i] = other.buf[i];
    }//deep copy for assignment operation

// ^ copy constructor
    float& operator[](int i, int j){
        return this->buf[i * cols + j];
    }

    const float& operator[](int i, int j) const {   // const overload for reads
        return this->buf[i * cols + j];
    }
   
    void clear_values(){
        for(int i = 0; i < this->rows; i++)
            for(int j = 0; j < this->cols; j++)
                this->buf[i * cols + j] = 0.0f;
    }

    void fill_random_values(){
        for(int i = 0; i < this->rows; i++)
            for(int j = 0; j < this->cols; j++)
                this->buf[i * cols + j] = random_value(1);
    }

    FloatMatrix2D operator+(const FloatMatrix2D &other) const{
        if(this->rows == other.rows && this->cols == other.cols){
            FloatMatrix2D sum = FloatMatrix2D(this->rows, this->cols);
            sum.clear_values();
            for(int i = 0; i < this->rows; i++)
                for(int j = 0; j < this->cols; j++)
                    sum[i, j] = (*this)[i, j] + other[i, j];
            return sum;
        }
        else
            throw std::runtime_error("Matrices to be added don't have same dimensions.\n");
    }

    void operator+=(const FloatMatrix2D &other){
        if(this->rows == other.rows && this->cols == other.cols){
            for(int i = 0; i < this->rows; i++)
                for(int j = 0; j < this->cols; j++)
                    (*this)[i, j] = (*this)[i, j] + other[i, j];
        }
        else
            throw std::runtime_error("Matrices to be added don't have same dimensions.\n");
    }

    FloatMatrix2D operator-(const FloatMatrix2D &other) const{
        if(this->rows == other.rows && this->cols == other.cols){
            FloatMatrix2D sum = FloatMatrix2D(this->rows, this->cols);
            sum.clear_values();
            for(int i = 0; i < this->rows; i++)
                for(int j = 0; j < this->cols; j++)
                    sum[i, j] = (*this)[i, j] - other[i, j];
            return sum;
        }
        else
            throw std::runtime_error("Matrices to be added don't have same dimensions.\n");
    }

    void operator-=(const FloatMatrix2D &other){
        if(this->rows == other.rows && this->cols == other.cols){
            for(int i = 0; i < this->rows; i++)
                for(int j = 0; j < this->cols; j++)
                    (*this)[i, j] = (*this)[i, j] - other[i, j];
        }
        else
            throw std::runtime_error("Matrices to be added don't have same dimensions.\n");
    }

    /* Returns this * new float matrix `other` */
    FloatMatrix2D operator*(const FloatMatrix2D &other) const{
        if(this->cols != other.rows)
            throw std::runtime_error("Incompatible matrices for multiplication.\n");
        FloatMatrix2D product = FloatMatrix2D(this->rows, other.cols);
        product.clear_values();  // to clear possible garbage values
        for(int i = 0; i < this->rows; i++)
            for(int j = 0; j < this->cols; j++){
                float acc = 0;
                for(int k = 0; k < this->cols; k++)
                    acc += (*this)[i, k] * other[k, j];
                product[i, j] = acc;
            }
        return product;
    }

    FloatMatrix2D operator*(float scale){
        FloatMatrix2D scaled = FloatMatrix2D(this->rows, this->cols);
        scaled.apply_scale(scale);
        return scaled;
    }

    void operator*=(float scale){
        this->apply_scale(scale);
    }

    FloatMatrix2D post_multiply_transpose_of(FloatMatrix2D &mat_to_be_transposed){
        if(this->cols != mat_to_be_transposed.cols)
            throw std::runtime_error("Matrices not compatible for multiplication.\n");
        FloatMatrix2D product = FloatMatrix2D(this->rows, mat_to_be_transposed.rows);
        product.clear_values();  // to clear possible garbage values
        for(int i = 0; i < this->rows; i++)
            for(int j = 0; j < this->cols; j++){
                float acc = 0;
                for(int k = 0; k < this->cols; k++)
                    acc += (*this)[i, k] * mat_to_be_transposed[j, k];
                product[i, j] = acc;
            }
        return product;
    }

    FloatMatrix2D pre_mutiply_transpose_of(FloatMatrix2D &mat_to_be_transposed){
        if(mat_to_be_transposed.rows != this->rows)
            throw std::runtime_error("Matrices not compatible for multiplication.\n");
        FloatMatrix2D product = FloatMatrix2D(mat_to_be_transposed.cols, this->cols);
        product.clear_values();  // to clear possible garbage values
        
        for(int j = 0; j < product.rows; j++)
            for(int i = 0; i < product.cols; i++){
                float acc = 0;
                for(int k = 0; k < this->rows; k++)
                    acc += mat_to_be_transposed[k, j] * (*this)[k, i];
                product[j, i] = acc;
            }

        return product;
    }

    // FloatMatrix2D T(){
    //     FloatMatrix2D transposed = (*this);
        
    //     transposed.rows 
    // }

    // FloatMatrix2D transposed(){
    //     return this->T();
    // }

    FloatMatrix2D hadmard_product(FloatMatrix2D &other){
        if(!(this->rows == other.rows && this->cols == other.cols))
            throw std::runtime_error("Matrices not compatible for multiplication.\n");
        FloatMatrix2D product = FloatMatrix2D(this->rows, other.cols);
        product.clear_values();  // to clear possible garbage values
        for(int i = 0; i < this->rows; i++)
            for(int j = 0; j < this->cols; j++)
                product[i, j] = (*this)[i, j] * other[i, j];
        return product;
    }

    void apply_scale(float scale){
        for(int i = 0; i < this->rows; i++)
            for(int j = 0; j < this->cols; j++)
                (*this)[i, j] *= scale;
    }

    void apply_fn(float (*fn)(float)){
        for(int i = 0; i < this->rows; i++)
            for(int j = 0; j < this->cols; j++)
                (*this)[i, j] = fn((*this)[i, j]);
    }

    FloatMatrix2D flatten_to_1D(){
        FloatMatrix2D flattened(this->rows * this->cols, 1);
        flattened.buf = this->buf;
        return flattened;
    }

    friend void operator<<(std::ostream &x, FloatMatrix2D &mat);
}; 

void operator<<(std::ostream &x, FloatMatrix2D &mat){
    if(mat.rows == 0 || mat.cols == 0)
        return;
    std::cout << "[ ";
    std::cout << "[ ";

    std::cout << mat[0, 0];
    for(int j = 0; j < mat.cols; j++)
        std::cout << ", " << mat[0, j];
    std::cout << " ]";
    for(int i = 1; i < mat.rows; i++){
        std::cout << ", [ ";
        std::cout << mat[i, 0];
        for(int j = 0; j < mat.cols; j++)
            std::cout << ", " << mat[0, j];
        std::cout << " ]";
    }
    std::cout << " ]";
}

inline FloatMatrix2D operator*(float scale, FloatMatrix2D &mat){
    return mat * scale;
}


#endif