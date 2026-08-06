#include <time.h>
#include <stdio.h>
#include <math.h>
#include <random>

__global__ void matrixMultiplication_kernel(float *A, float *B, float *C, unsigned int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int column = blockIdx.x * blockDim.x + threadIdx.x;

    // rows are contigous in memory
    if (row < N && column < N)
    {
        float sum = 0.0f;
        for (int i = 0; i < N; i++)
        {
            sum += A[row * N + i] * B[i * N + column];
        }
        C[row * N + column] = sum;
    }
}

void matrixMultiplication_gpu(float *A, float *B, float *C, unsigned int N)
{
    clock_t start_malloc = clock();
    float *A_d, *B_d, *C_d;
    cudaMalloc((void **)&A_d, N * N * sizeof(float));
    cudaMalloc((void **)&B_d, N * N * sizeof(float));
    cudaMalloc((void **)&C_d, N * N * sizeof(float));

    // This makes the main thread wait until the malloc operations are done
    cudaDeviceSynchronize();
    clock_t end_malloc = clock();
    double elapsed_seconds_cudamalloc = (double)(end_malloc - start_malloc) / CLOCKS_PER_SEC;
    printf("GPU allocation time: %f seconds\n", elapsed_seconds_cudamalloc);

    // Copy data to GPU
    clock_t start_memcpy = clock();
    cudaMemcpy(A_d, A, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B, N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    clock_t end_memcpy = clock();
    double elapsed_seconds_memcpy = (double)(end_memcpy - start_memcpy) / CLOCKS_PER_SEC;
    printf("copy to GPU time: %f seconds\n", elapsed_seconds_memcpy);

    // Do matrix multiplication
    clock_t start_MM = clock();
    dim3 numThreadsPerBlock(32, 32, 1);
    dim3 numBlocks((N + numThreadsPerBlock.x - 1) / numThreadsPerBlock.x, (N + numThreadsPerBlock.y - 1) / numThreadsPerBlock.y);

    matrixMultiplication_kernel<<<numBlocks, numThreadsPerBlock>>>(A_d, B_d, C_d, N);
    cudaDeviceSynchronize();
    clock_t end_MM = clock();
    double elapsed_seconds_MM = (double)(end_MM - start_MM) / CLOCKS_PER_SEC;
    printf("Matrix Multiplication time: %f seconds\n", elapsed_seconds_MM);

    clock_t start_memcpy_to_cpu = clock();
    cudaMemcpy(C, C_d, N * N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    clock_t end_memcpy_to_cpu = clock();
    double elapsed_seconds_memcpy_to_cpu = (double)(end_memcpy_to_cpu - start_memcpy_to_cpu) / CLOCKS_PER_SEC;
    printf("copy to CPU time: %f seconds\n", elapsed_seconds_memcpy_to_cpu);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}

int main()
{
    constexpr unsigned int N = 20;
    float A[N * N];
    float B[N * N];
    float C[N * N];

    std::random_device random_device;
    std::mt19937 generator(random_device());
    std::uniform_int_distribution<unsigned int> distribution(0, 255);

    for (unsigned int i = 0; i < N * N; ++i)
    {
        A[i] = static_cast<float>(distribution(generator));
        B[i] = static_cast<float>(distribution(generator));
    }

    matrixMultiplication_gpu(A, B, C, N);

    return 0;
}
