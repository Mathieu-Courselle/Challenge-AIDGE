#ifndef LIBDNN_H
#define LIBDNN_H

#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

EXPORT void forward(const float* data_0_Conv_input_0,float** data_4_Conv_output_0);

#ifdef __cplusplus
}
#endif

#endif // LIBDNN_H